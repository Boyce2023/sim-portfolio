#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 5: 2026-02-28 Physical Truncation Zero-Drift Proof, AST Audit & Summary JSON."""
from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import fusion_common as fc  # noqa: E402
import step1_bull_sector_early_catch as s1  # noqa: E402
import step3_macro_radar_eval as s3  # noqa: E402
import step4a_l45_zsxq_fusion as s4a  # noqa: E402
import step4b_bull_sector_swing as s4b  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _diff_parquets(full_p: Path, trunc_p: Path, key_cols: list[str], cutoff: str = "2026-02-28", dt_col: str = "trade_date") -> dict[str, Any]:
    a = pd.read_parquet(full_p)
    a = a[a[dt_col] <= cutoff].sort_values(key_cols).reset_index(drop=True)
    b = pd.read_parquet(trunc_p)
    b = b[b[dt_col] <= cutoff].sort_values(key_cols).reset_index(drop=True)
    assert len(a) == len(b), f"Row mismatch {full_p.name}: {len(a)} vs {len(b)}"
    assert list(a.columns) == list(b.columns), f"Col mismatch {full_p.name}"
    max_abs, worst_col, nan_mm, str_mm = 0.0, "", 0, 0
    for col in a.columns:
        if pd.api.types.is_numeric_dtype(a[col]):
            va = a[col].to_numpy(dtype=np.float64)
            vb = b[col].to_numpy(dtype=np.float64)
            na, nb = np.isnan(va), np.isnan(vb)
            nan_mm += int(np.sum(na != nb))
            both = (~na) & (~nb)
            if np.any(both):
                d = float(np.max(np.abs(va[both] - vb[both])))
                if d > max_abs:
                    max_abs, worst_col = d, col
        else:
            str_mm += int(np.sum(a[col].fillna("").astype(str).to_numpy() != b[col].fillna("").astype(str).to_numpy()))
    return {
        "rows": int(len(a)), "max_abs_diff": max_abs, "worst_col": worst_col,
        "nan_mismatch": nan_mm, "str_mismatch": str_mm,
        "pass": bool(max_abs == 0.0 and nan_mm == 0 and str_mm == 0),
    }


def verify_ast_hygiene() -> dict[str, Any]:
    """AST-scan all python files in WORK_DIR for D12 yfinance, fwd_* usage, or api.zsxq.com."""
    yf_hits, fwd_hits, api_hits = [], [], []
    for py in sorted(WORK_DIR.glob("*.py")):
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "yfinance" in alias.name:
                        yf_hits.append(py.name)
            elif isinstance(node, ast.ImportFrom) and node.module and "yfinance" in node.module:
                yf_hits.append(py.name)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value
                if py.name != "step5_truncation_and_report.py":
                    if "api.zsxq" in val:
                        api_hits.append(f"{py.name}:{node.lineno}")
                    if val.startswith("fwd_") and val != "fwd_":
                        fwd_hits.append(f"{py.name}:{node.lineno}")
    return {
        "yfinance_imports": yf_hits, "fwd_col_refs": fwd_hits, "zsxq_api_calls": api_hits,
        "pass": (len(yf_hits) == 0 and len(fwd_hits) == 0 and len(api_hits) == 0),
    }


def run_truncation_checks(cutoff: str = "2026-02-28") -> dict[str, Any]:
    """Re-run all feature builders & simulators strictly truncated <= 2026-02-28 and verify zero drift."""
    fc.build_zsxq_post_derived(cutoff, use_cache=False)
    s1.run_step1(cutoff, save_outputs=False)
    s3.run_step3(cutoff, save_outputs=False)

    d_mkt = _diff_parquets(fc.CACHE_DIR / "zsxq_mkt_daily_20261203.parquet", fc.CACHE_DIR / "zsxq_mkt_daily_20260228.parquet", ["trade_date"])
    d_dig = _diff_parquets(fc.CACHE_DIR / "zsxq_theme_digit_20261203.parquet", fc.CACHE_DIR / "zsxq_theme_digit_20260228.parquet", ["trade_date", "theme_layer", "theme_id"])
    d_sec = _diff_parquets(fc.CACHE_DIR / "bull_sector_state_20261203.parquet", fc.CACHE_DIR / "bull_sector_state_20260228.parquet", ["trade_date", "theme_layer", "theme_id"])
    d_mac = _diff_parquets(fc.CACHE_DIR / "macro_daily_20261203.parquet", fc.CACHE_DIR / "macro_daily_20260228.parquet", ["trade_date"])

    # Step 4A IS parity
    res4a_full = s4a.run_step4a("2026-12-02", save_outputs=False)
    res4a_tr = s4a.run_step4a(cutoff, save_outputs=False)
    df_f4a = res4a_full["showdown_df"].set_index("vid")
    df_t4a = res4a_tr["showdown_df"].set_index("vid")
    max_mult_4a = float(np.max(np.abs(df_f4a["is_mult"] - df_t4a["is_mult"])))
    max_t1_4a = float(np.max(np.abs(df_f4a["is_t1_d_pp"] - df_t4a["is_t1_d_pp"])))

    # Step 4B IS parity (closed trades <= 2026-02-28 and IS mults)
    res4b_tr = s4b.run_step4b(cutoff, save_outputs=False)
    df_f4b = pd.read_csv(WORK_DIR / "standalone_sector_swing.csv").set_index("vid")
    df_t4b = res4b_tr["swing_df"].set_index("vid")
    max_mult_4b = float(np.max(np.abs(df_f4b["is_mult"] - df_t4b["is_mult"])))
    max_ew_4b = float(np.max(np.abs(df_f4b["is_ew_pct"] - df_t4b["is_ew_pct"])))

    return {
        "cutoff": cutoff,
        "zsxq_mkt_daily": d_mkt,
        "zsxq_theme_digit": d_dig,
        "bull_sector_state": d_sec,
        "macro_daily": d_mac,
        "l45_fusion_is_max_mult_diff": max_mult_4a,
        "l45_fusion_is_t1_diff": max_t1_4a,
        "swing_is_max_mult_diff": max_mult_4b,
        "swing_is_max_ew_diff": max_ew_4b,
        "all_pass": bool(
            d_mkt["pass"] and d_dig["pass"] and d_sec["pass"] and d_mac["pass"]
            and max_mult_4a == 0.0 and max_t1_4a == 0.0 and max_mult_4b == 0.0 and max_ew_4b == 0.0
        ),
    }


def build_summary_json(trunc_res: dict[str, Any], ast_res: dict[str, Any]) -> dict[str, Any]:
    df1 = pd.read_csv(WORK_DIR / "bull_sector_early_catch.csv")
    df2 = pd.read_csv(WORK_DIR / "limitup_solid_vs_fluffy.csv")
    df3 = pd.read_csv(WORK_DIR / "macro_radar_eval.csv")
    df4a = pd.read_csv(WORK_DIR / "l45_fusion_showdown.csv")
    df4b = pd.read_csv(WORK_DIR / "standalone_sector_swing.csv")

    t1_top15 = df1[df1["row_type"] == "BULL_TOP15_EARLY_CATCH"].dropna(axis=1, how="all")
    t1_port = df1[df1["row_type"] == "PORTFOLIO_EXCESS"].dropna(axis=1, how="all")

    def _clean_rec(d: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(d.to_json(orient="records", force_ascii=False))

    summary = {
        "title": "ZSXQ Phase 2B 买方策略融合、大牛板块早期捕捉与短线实证报告",
        "is_period": [fc.IS_LO, fc.IS_HI],
        "oos_period": [fc.OOS_LO, fc.OOS_HI],
        "benchmarks": {
            "sh000300": {"is_pct": 20.63, "oos_pct": -14.14},
            "sh000905": {"is_pct": 46.80, "oos_pct": -23.84},
            "sh000852": {"is_pct": 37.80, "oos_pct": -25.49},
            "sz399006": {"is_pct": 52.12, "oos_pct": -25.19},
        },
        "ast_hygiene": ast_res,
        "truncation_20260228": trunc_res,
        "task1_bull_sector_early_catch": {
            "n_top15": int(len(t1_top15)),
            "early_hit_lt30_all": int(t1_top15["early_hit_lt30"].sum()),
            "sm_ge3d_lt30_all": int((t1_top15["sm_days_lt30_all"] >= 3).sum()),
            "sm_ge3d_lt30_post07": int((t1_top15["sm_days_lt30_post07"] >= 3).sum()),
            "naive_ge3d_lt30_all": int((t1_top15["naive_days_lt30_all"] >= 3).sum()),
            "t2m_ge3d_lt30_all": int((t1_top15["t2m_days_lt30_all"] >= 3).sum()),
            "mean_lead_days_to_30pct": round(float(t1_top15["lead_days_to_30pct"].mean()), 1),
            "mean_lead_days_to_peak": round(float(t1_top15["lead_days_to_peak"].mean()), 1),
            "top15_rows": _clean_rec(t1_top15),
            "portfolio_all191": _clean_rec(t1_port[t1_port["layer"] == "ALL_191"]),
        },
        "task2_limitup_solid_vs_fluffy": _clean_rec(df2[df2["pool"] != "ALL_POOLS"]),
        "task3_macro_radar_r20_key": _clean_rec(df3[(df3["horizon"] == "r20") & (df3["indicator"].isin(["policy_macro_z60_5d", "top3_sov_sub_5d", "risk_alert_share_5d", "eod_neg_div_3d"]))]),
        "task4a_l45_fusion": _clean_rec(df4a),
        "task4b_standalone_swing": _clean_rec(df4b),
    }
    (WORK_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main() -> int:
    t0 = time.time()
    ast_res = verify_ast_hygiene()
    trunc_res = run_truncation_checks("2026-02-28")
    summary = build_summary_json(trunc_res, ast_res)
    print("=== AST HYGIENE ===", json.dumps(ast_res, ensure_ascii=False))
    print("=== 2026-02-28 TRUNCATION ZERO-DRIFT ===", json.dumps(trunc_res, ensure_ascii=False, indent=2))
    print(f"Done in {round(time.time() - t0, 2)}s")
    assert ast_res["pass"], "AST HYGIENE FAILED!"
    assert trunc_res["all_pass"], "TRUNCATION ZERO-DRIFT CHECK FAILED!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
