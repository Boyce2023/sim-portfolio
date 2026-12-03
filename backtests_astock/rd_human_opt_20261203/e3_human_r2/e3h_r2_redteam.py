#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3h_r2_redteam.py — Round 2 Red-Team Verification & Single-Strategy Forward Mirror Exporter.
Zero yfinance (D12). Uses R1 read-only caches cleanly without mutating R1.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import e3v3_loader
from e3v3_eval import EX924_HI, EX924_LO, SPLIT_FULL, SPLIT_IS, SPLIT_VAL, SPLIT_VAULT, build_daily_mtm_s1, calc_mdd, eval_split_d15, select_s1_trades
from e3v3_factors_500 import build_500vec_context, enrich_500plus
from e3v3_factors_base import build_base_factor_context, enrich_base_286
from e3v3_pool import compute_v2_sc_b, extract_wide_20cm_pool
from e3v3_scorecards import attach_eco_flags
from e3h_exits import simulate_exit_vec as _unused  # keep local import clear
from e3h_name_consensus import build_name_consensus_ctx
from e3h_r2_exits import simulate_exit_vec
from e3h_r2_scorecards import attach_human_tie_h1, compute_sc_h_r2_all


def _split_lbl(dt: str) -> str:
    if dt <= "2023-12-31":
        return "IS_20_23"
    if EX924_LO <= dt <= EX924_HI:
        return "VAL_924_EX"
    if dt <= "2025-06-30":
        return "VAL_24_25H1"
    return "VAULT_25H2_26"


def verify_truncation_r2(tr_r2_full: pd.DataFrame, base_mask_r2_fn: Any) -> dict[str, Any]:
    d_tr = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2024-12-31", use_cache=True)
    bctx_tr = build_base_factor_context(d_tr, end_cutoff="2024-12-31")
    ctx500_tr = build_500vec_context(d_tr, bctx_tr, end_cutoff="2024-12-31")
    nc_tr = build_name_consensus_ctx(d_tr, end_cutoff="2024-12-31")
    raw_tr = extract_wide_20cm_pool(d_tr, lo_date="2020-08-24", hi_date="2024-12-31", min_ret=0.015, min_vol=1.05)
    enr_b, dims_b = enrich_base_286(raw_tr, d_tr, bctx_tr)
    enr_b = compute_v2_sc_b(enr_b)
    enr_tr, _ = enrich_500plus(enr_b, dims_b, d_tr, bctx_tr, ctx500_tr)
    enr_tr = attach_eco_flags(enr_tr, d_tr)
    trad60_tr = compute_sc_h_r2_all(enr_tr[base_mask_r2_fn(enr_tr)].copy(), d_tr, nc_tr)
    cand_tr = trad60_tr[(trad60_tr["he_r2_int"] >= 82) & (trad60_tr["d12_zb20_rate"] > 0.001) & trad60_tr["eco_r10_pass"]].copy()
    cand_tr["g_best"], cand_tr["ex_best"], _ = simulate_exit_vec(cand_tr, d_tr, "X16_TP30_T16_60_EXT2", "EOD")
    tr_trunc = select_s1_trades(cand_tr, "g_best", "ex_best", rk_col="he_r2_score", bps=50, lo="2020-08-24", hi="2024-12-31")

    safe_hi = str(d_tr["dates"][-15])
    fp = tr_r2_full[tr_r2_full["buy_date"] <= safe_hi].copy()
    tp = tr_trunc[tr_trunc["buy_date"] <= safe_hi].copy()
    m = fp.merge(tp, on=["buy_date", "code"], how="outer", suffixes=("_full", "_trunc"))
    both = m[m["g_best_full"].notna() & m["g_best_trunc"].notna()]
    max_rd = round(float(np.max(np.abs(both["g_best_full"] - both["g_best_trunc"]))), 8) if len(both) else 0.0
    max_sd = round(float(np.max(np.abs(both["he_r2_score_full"] - both["he_r2_score_trunc"]))), 6) if len(both) else 0.0
    return {
        "cutoff": "2024-12-31", "safe_buy_date_hi": safe_hi,
        "n_full_closed": int(len(fp)), "n_trunc_closed": int(len(tp)), "n_matched": int(len(both)),
        "max_abs_ret_diff": max_rd, "max_abs_score_diff": max_sd,
        "pass": bool(len(fp) == len(tp) == len(both) and max_rd < 1e-6 and max_sd < 1e-4),
    }


def run_expanding_wf_r2(cand_r2: pd.DataFrame, cand_r1: pd.DataFrame, d: dict[str, Any]) -> list[dict[str, Any]]:
    specs = [
        ("2020-08-24..2023-12-31", "2024_ex924", "2024-01-01", "2024-12-31", True),
        ("2020-08-24..2023-12-31", "2024_raw", "2024-01-01", "2024-12-31", False),
        ("2020-08-24..2024-12-31", "2025_full", "2025-01-01", "2025-12-31", False),
        ("2020-08-24..2025-12-31", "2026_ytd", "2026-01-01", "2026-12-01", False),
    ]
    out = []
    for tw, lbl, lo, hi, ex924 in specs:
        r2_res = eval_split_d15(cand_r2, d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps_list=(50,), periods=[(lbl, lo, hi, ex924)])["50bps"][lbl]
        r1_res = eval_split_d15(cand_r1, d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(50,), periods=[(lbl, lo, hi, ex924)])["50bps"][lbl]
        out.append({"train_window": tw, "test_label": lbl, "sc_h_elite_r2": r2_res, "sc_h_elite_r1": r1_res})
    return out


def run_r2_stress_and_loo(trad30: pd.DataFrame, trad60: pd.DataFrame, d: dict[str, Any]) -> dict[str, Any]:
    pds = [SPLIT_IS, SPLIT_VAL, SPLIT_VAULT, SPLIT_FULL]
    pool30 = trad30[(trad30["d12_zb20_rate"] > 0.001) & trad30["eco_r10_pass"]].copy()
    pool60 = trad60[(trad60["d12_zb20_rate"] > 0.001) & trad60["eco_r10_pass"]].copy()

    amt_grid = {}
    for amin in (3000, 4500, 5000, 5500, 6000, 6500, 7000, 8000):
        sub = pool30[pool30["cand_amt_wan"] >= float(amin)].copy()
        sub = attach_human_tie_h1(sub)
        sub["rk_a"] = sub["he_r2_int"].astype(float) + sub["tie_h1"]
        amt_grid[f"amt_{amin}w"] = eval_split_d15(sub[sub["he_r2_int"] >= 82], d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="rk_a", bps_list=(50,), periods=pds)["50bps"]

    thr_grid = {f"thr_{t}": eval_split_d15(pool60[pool60["he_r2_int"] >= t], d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps_list=(50,), periods=pds)["50bps"] for t in (80, 81, 82, 83, 84)}

    exit_grid = {}
    for rl in ("X16_TP30_T16_60_EXT2", "X16_TP30_T16_60", "X16_TP30_T16_60_EXT3", "X3_TP30_EXT8_NBL_EXT2", "X3_TP30_EXT8_NBL", "X17_TP28_T15_65", "X18_TP25_T15_60", "X19_TP35_T18_60", "X4_TP30_T12_65", "E11_TP15_EXT8_NBL", "E14_TP15_H5"):
        exit_grid[rl] = eval_split_d15(pool60[pool60["he_r2_int"] >= 82], d, f"g_{rl}", f"ex_{rl}", rk_col="he_r2_score", bps_list=(50,), periods=pds)["50bps"]

    ablation_r2 = {
        "FULL_R2": eval_split_d15(pool60[pool60["he_r2_int"] >= 82], d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps_list=(50,), periods=pds)["50bps"],
        "DROP_p50_301_pen": eval_split_d15(pool60[pool60["he_int"] >= 82], d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_score", bps_list=(50,), periods=pds)["50bps"],
        "DROP_p50_only_keep_301": eval_split_d15(pool60[np.clip(pool60["he_int"] + np.where(pool60["n1_is_chinext_301"] > 0.5, -2, 0), 0, 100) >= 82], d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps_list=(50,), periods=pds)["50bps"],
        "DROP_301_only_keep_p50": eval_split_d15(pool60[np.clip(pool60["he_int"] + np.where(pool60["d4_close_raw"] >= 50.0, -2, 0), 0, 100) >= 82], d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps_list=(50,), periods=pds)["50bps"],
        "DROP_ext2_to_ext1": exit_grid["X16_TP30_T16_60"],
        "DROP_amt6000_to_3000": eval_split_d15(pool30[pool30["he_r2_int"] >= 82], d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps_list=(50,), periods=pds)["50bps"],
    }
    return {"amt_plateau": amt_grid, "thr_grid": thr_grid, "exit_grid": exit_grid, "ablation_r2": ablation_r2}


def build_forward_mirror(tr_r2: pd.DataFrame, cand_r2: pd.DataFrame, d: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    dates = d["dates"]
    lo, hi = "2020-08-24", "2026-12-01"
    mask = (dates >= lo) & (dates <= hi)
    cal_idx = np.flatnonzero(mask)
    cal_dates = [str(dates[ti]) for ti in cal_idx]

    dr_50, _ = build_daily_mtm_s1(tr_r2, d, "g_best", "ex_best", bps=50, lo=lo, hi=hi, ex924=False)
    dr_80, _ = build_daily_mtm_s1(tr_r2, d, "g_best", "ex_best", bps=80, lo=lo, hi=hi, ex924=False)

    c300, c1k = d["csi300_c"], d["csi1000_c"]
    r300_all = np.zeros(len(dates)); r300_all[1:] = c300[1:] / np.maximum(c300[:-1], 1e-9) - 1.0
    r1k_all = np.zeros(len(dates)); r1k_all[1:] = c1k[1:] / np.maximum(c1k[:-1], 1e-9) - 1.0
    r300, r1k = r300_all[cal_idx], r1k_all[cal_idx]

    active_code = [""] * len(cal_idx)
    ti_to_pos = {int(ti): pos for pos, ti in enumerate(cal_idx)}
    for r in tr_r2.itertuples(index=False):
        for tc in range(int(r.buy_ti), int(r.ex_best) + 1):
            if tc in ti_to_pos:
                active_code[ti_to_pos[tc]] = str(r.code).zfill(6)

    nav_50 = np.cumprod(1.0 + dr_50)
    nav_80 = np.cumprod(1.0 + dr_80)
    nav_300 = np.cumprod(1.0 + r300)
    nav_1k = np.cumprod(1.0 + r1k)

    df_nav = pd.DataFrame({
        "date": cal_dates, "split": [_split_lbl(dt) for dt in cal_dates],
        "s1_daily_ret_50bps": np.round(dr_50, 8), "s1_nav_50bps": np.round(nav_50, 6),
        "s1_daily_ret_80bps": np.round(dr_80, 8), "s1_nav_80bps": np.round(nav_80, 6),
        "csi300_daily_ret": np.round(r300, 8), "csi300_nav": np.round(nav_300, 6),
        "csi1000_daily_ret": np.round(r1k, 8), "csi1000_nav": np.round(nav_1k, 6),
        "in_pos_s1": [1 if c else 0 for c in active_code], "active_code_s1": active_code,
    })
    df_nav.to_csv(out_dir / "forward_mirror_daily_nav.csv", index=False)

    tr_records = []
    for r in tr_r2.itertuples(index=False):
        g = float(r.g_best)
        tr_records.append({
            "strategy": "E3_SC_H_ELITE_R2", "buy_date": str(r.buy_date), "exit_date": str(r.exit_date),
            "split": str(r.split), "code6": str(r.code).zfill(6), "name": str(r.name), "theme": str(r.theme),
            "score_int": int(r.he_r2_int), "score": round(float(r.he_r2_score), 6),
            "cand_amt_wan": round(float(r.cand_amt_wan), 2), "float_mv_yi": round(float(r.float_mv_yi), 2),
            "gross_ret": round(g, 6), "net_ret_50bps": round((1.0 + g) * 0.995 - 1.0, 6),
            "net_ret_80bps": round((1.0 + g) * 0.992 - 1.0, 6), "hold_days": int(r.hold_days), "exit_reason": str(r.rsn_best),
        })

    mirror = {
        "strategy_id": "E3_SC_H_ELITE_R2",
        "strategy_cn": "20cm 热点低位首动补涨（人脑共识二轮精准版）",
        "window": "2020-08-24 .. 2026-12-01",
        "n_calendar_days": len(cal_dates),
        "n_s1_trades": len(tr_records),
        "full_nav_50bps": round(float(nav_50[-1]), 4),
        "full_mdd_50bps_pct": round(calc_mdd(dr_50), 2),
        "full_nav_80bps": round(float(nav_80[-1]), 4),
        "daily_series": df_nav.to_dict(orient="records"),
        "trades": tr_records,
    }
    (out_dir / "forward_mirror.json").write_text(json.dumps(mirror, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"daily_nav_csv": str(out_dir / "forward_mirror_daily_nav.csv"), "mirror_json": str(out_dir / "forward_mirror.json"), "n_days": len(cal_dates), "n_trades": len(tr_records), "full_nav_50bps": round(float(nav_50[-1]), 4), "full_mdd_pct": round(calc_mdd(dr_50), 2)}
