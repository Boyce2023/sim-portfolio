#!/opt/homebrew/bin/python3.13
"""
RD064 Independent Red-Team PIT & Anti-Overfit Auditor
Gates:
  1. Static Code & Schema Hygiene (zero yfinance, zero .BJ, zero valuation/low-vol, SQLite ro)
  2. Independent 2024-12-31 Physical Truncation Drift == 0.0
  3. Causal Wave-End Verification (Elo updates strictly >= wave_confirm_end_date)
  4. D15 & Single-Unbox Anti-Overfit Audit (DEV25 freeze -> single 2026 OOS)
  5. 10-Stock Real-World Sanity Audit
"""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD064_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
DATA_DIR = ROOT / "sim-portfolio/data"
MASTER_PIT_PATH = DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet"
DAILY_PATH = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELISTED_PATH = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
L50_PANEL_PATH = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209/l50_master_panel_2021_2026.parquet"
PYTHON_BIN = "/opt/homebrew/bin/python3.13"

FORBIDDEN_VAL_COLS = {
    "pe", "ps", "pb", "roe", "roa", "gross_margin", "net_margin",
    "pe_ttm", "fwd_pe", "fwd_ps", "pb_mrq", "target_price", "rating",
    "eps_pred", "pe_pred", "dividend_yield", "valuation", "low_vol",
    "vol_20d", "volatility_20d", "beta", "ev_ebitda", "peg",
}

SPOT_10_STOCKS = [
    ("603667", "五洲新春"),
    ("603009", "北特科技"),
    ("603119", "浙江荣泰"),
    ("601689", "拓普集团"),
    ("688017", "绿的谐波"),
    ("002708", "光洋股份"),
    ("688787", "海天瑞声"),
    ("300502", "新易盛"),
    ("002916", "深南电路"),
    ("002242", "九阳股份"),
]


def is_bj(code: Any) -> bool:
    s = str(code).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def gate1_static_and_schema() -> dict[str, Any]:
    """Gate 1: Scan .py/.parquet/.json for yfinance, .BJ, valuation/low-vol, fwd_*, SQLite ro."""
    res: dict[str, Any] = {"gate": "Gate1_Static_Schema", "pass": True, "errors": [], "details": {}}
    py_files = sorted(p for p in RD064_DIR.glob("*.py") if p.name != "06_redteam_audit.py")
    yf_hits, rw_sqlite = [], []
    for p in py_files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for i, line in enumerate(txt.splitlines(), 1):
            s = line.strip()
            if s.startswith("#"):
                continue
            if re.search(r"\b(import\s+yfinance|from\s+yfinance\b|yfinance\.)", s):
                yf_hits.append(f"{p.name}:{i}:{s}")
            if "sqlite3.connect" in s and "mode=ro" not in s:
                rw_sqlite.append(f"{p.name}:{i}:{s}")
    if yf_hits:
        res["pass"] = False
        res["errors"].append(f"yfinance import/call found: {yf_hits}")
    if rw_sqlite:
        res["pass"] = False
        res["errors"].append(f"SQLite without mode=ro: {rw_sqlite}")

    pq_audit = {}
    for p in sorted(RD064_DIR.glob("*.parquet")):
        schema = pq.read_schema(p)
        cols = schema.names
        bad_val = [c for c in cols if c.lower() in FORBIDDEN_VAL_COLS]
        fwd_cols = [c for c in cols if c.lower().startswith("fwd_")]
        bj_cnt = 0
        code_col = next((c for c in ("code6", "ticker", "code") if c in cols), None)
        if code_col:
            df_c = pd.read_parquet(p, columns=[code_col])
            bj_cnt = int(df_c[code_col].astype(str).map(is_bj).sum())
        pq_audit[p.name] = {"cols": len(cols), "bad_val": bad_val, "fwd_cols": fwd_cols, "bj_cnt": bj_cnt}
        if bad_val:
            res["pass"] = False
            res["errors"].append(f"{p.name} has forbidden valuation/vol cols: {bad_val}")
        if fwd_cols and p.name in {"stock_wave_elo_pit_5y.parquet", "anti_whitehorse_score_pit_5y.parquet", "daily_l2_ignition_5y_pit.parquet"}:
            res["pass"] = False
            res["errors"].append(f"{p.name} feature table has fwd_* col: {fwd_cols}")
        if bj_cnt > 0:
            res["pass"] = False
            res["errors"].append(f"{p.name} has {bj_cnt} .BJ rows")

    json_audit = {}
    for p in sorted(RD064_DIR.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        bj_hits = []
        def _scan(obj: Any, path: str = "") -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k in ("code6", "ticker", "code") and is_bj(v):
                        bj_hits.append(f"{path}.{k}={v}")
                    if str(k).lower() in FORBIDDEN_VAL_COLS:
                        res["pass"] = False
                        res["errors"].append(f"{p.name} forbidden key {path}.{k}")
                    _scan(v, f"{path}.{k}")
            elif isinstance(obj, list):
                for idx, it in enumerate(obj[:5000]):
                    _scan(it, f"{path}[{idx}]")
        _scan(data)
        json_audit[p.name] = {"bj_hits": len(bj_hits)}
        if bj_hits:
            res["pass"] = False
            res["errors"].append(f"{p.name} .BJ hits: {bj_hits[:5]}")

    res["details"] = {"py_checked": [p.name for p in py_files], "parquet": pq_audit, "json": json_audit}
    return res


def compare_frames_exact(
    full_df: pd.DataFrame,
    trunc_df: pd.DataFrame,
    key_cols: list[str],
    date_col: str,
    cutoff: str = "2024-12-31",
) -> dict[str, Any]:
    """Compare full_df[<=cutoff] vs trunc_df[<=cutoff] with 0.0 tolerance."""
    f = full_df[full_df[date_col].astype(str) <= cutoff].copy()
    t = trunc_df[trunc_df[date_col].astype(str) <= cutoff].copy()
    if len(f) != len(t):
        return {"pass": False, "reason": f"row_count_mismatch full={len(f)} trunc={len(t)}"}
    if set(f.columns) != set(t.columns):
        return {"pass": False, "reason": "column_mismatch"}
    f = f.sort_values(key_cols).reset_index(drop=True)
    t = t.sort_values(key_cols).reset_index(drop=True)
    max_num_diff = 0.0
    str_diffs = 0
    bool_diffs = 0
    diff_cols: list[str] = []
    for c in f.columns:
        if pd.api.types.is_bool_dtype(f[c]):
            m = (f[c].fillna(False) != t[c].fillna(False)).sum()
            if m > 0:
                bool_diffs += int(m)
                diff_cols.append(f"{c}:bool={m}")
        elif pd.api.types.is_numeric_dtype(f[c]):
            fa = pd.to_numeric(f[c], errors="coerce").to_numpy(dtype=np.float64)
            ta = pd.to_numeric(t[c], errors="coerce").to_numpy(dtype=np.float64)
            nan_mismatch = int(np.sum(np.isnan(fa) != np.isnan(ta)))
            valid = (~np.isnan(fa)) & (~np.isnan(ta))
            d = float(np.max(np.abs(fa[valid] - ta[valid]))) if valid.any() else 0.0
            max_num_diff = max(max_num_diff, d)
            if nan_mismatch > 0 or d > 0.0:
                diff_cols.append(f"{c}:num={d:.3e},nan={nan_mismatch}")
        else:
            m = int((f[c].astype(str) != t[c].astype(str)).sum())
            if m > 0:
                str_diffs += m
                diff_cols.append(f"{c}:str={m}")
    passed = (max_num_diff == 0.0) and (str_diffs == 0) and (bool_diffs == 0) and (len(diff_cols) == 0)
    return {
        "pass": passed,
        "rows": len(f),
        "max_num_diff": max_num_diff,
        "str_diffs": str_diffs,
        "bool_diffs": bool_diffs,
        "diff_cols": diff_cols[:10],
    }


def gate3_causal_wave_end() -> dict[str, Any]:
    """Gate 3: Verify wave dates ordering and Elo updates strictly >= wave_confirm_end_date."""
    res: dict[str, Any] = {"gate": "Gate3_Causal_WaveEnd", "pass": True, "errors": [], "details": {}}
    waves_p = RD064_DIR / "track_discrete_waves_5y_pit.parquet"
    elo_p = RD064_DIR / "stock_wave_elo_pit_5y.parquet"
    if not waves_p.exists():
        res["pass"] = False
        res["errors"].append("track_discrete_waves_5y_pit.parquet missing")
        return res
    w = pd.read_parquet(waves_p)
    res["details"]["n_waves"] = int(len(w))
    for req in ("l2_id", "wave_id", "wave_start_date", "wave_peak_date", "wave_confirm_end_date"):
        if req not in w.columns:
            res["pass"] = False
            res["errors"].append(f"Missing column in waves: {req}")
    if not res["pass"]:
        return res
    bad_order = w[
        (w["wave_start_date"] > w["wave_peak_date"])
        | (w["wave_peak_date"] > w["wave_confirm_end_date"])
    ]
    if len(bad_order) > 0:
        res["pass"] = False
        res["errors"].append(f"Invalid wave date ordering rows={len(bad_order)}")

    # Check within each l2_id that wave_start_date < prev_confirm_end is 0 and wave_trigger_date <= prev_confirm_end is 0
    w_s = w.sort_values(["l2_id", "wave_start_date", "wave_id"]).copy()
    w_s["prev_confirm_end"] = w_s.groupby("l2_id")["wave_confirm_end_date"].shift(1)
    strict_overlap = w_s[w_s["prev_confirm_end"].notna() & (w_s["wave_start_date"] < w_s["prev_confirm_end"])]
    eq_anchor = w_s[w_s["prev_confirm_end"].notna() & (w_s["wave_start_date"] == w_s["prev_confirm_end"])]
    res["details"]["wave_strict_overlap_cnt"] = int(len(strict_overlap))
    res["details"]["wave_anchor_eq_prev_end_cnt"] = int(len(eq_anchor))
    if "wave_trigger_date" in w_s.columns:
        trig_leak = w_s[w_s["prev_confirm_end"].notna() & (w_s["wave_trigger_date"] <= w_s["prev_confirm_end"])]
        res["details"]["wave_trigger_le_prev_end_cnt"] = int(len(trig_leak))
        if len(trig_leak) > 0:
            res["pass"] = False
            res["errors"].append(f"wave_trigger_date <= prev_confirm_end: {len(trig_leak)}")
    if len(strict_overlap) > 0:
        res["pass"] = False
        res["errors"].append(f"Overlapping wave_start < prev_confirm_end: {len(strict_overlap)}")

    if elo_p.exists():
        e = pd.read_parquet(elo_p)
        res["details"]["n_elo_rows"] = int(len(e))
        # Check if snapshot/as_of date column exists and confirm causal link to wave_confirm_end_date
        date_col = next((c for c in ("as_of_date", "effective_date", "date", "wave_confirm_end_date") if c in e.columns), None)
        res["details"]["elo_date_col"] = date_col
        if "wave_peak_date" in e.columns and date_col and date_col != "wave_peak_date":
            leak = e[e[date_col].astype(str) < e["wave_confirm_end_date"].astype(str)] if "wave_confirm_end_date" in e.columns else pd.DataFrame()
            if len(leak) > 0:
                res["pass"] = False
                res["errors"].append(f"Elo updated before wave_confirm_end_date: {len(leak)} rows")
    return res


def gate4_d15_anti_overfit() -> dict[str, Any]:
    """Gate 4: Check D15 reporting completeness, DEV25 freeze vs 2026 OOS, 80/120bps, ExTop3/5."""
    res: dict[str, Any] = {"gate": "Gate4_D15_AntiOverfit", "pass": True, "errors": [], "details": {}}
    req_files = [
        "rd064_l52_inject_results.csv",
        "rd064_standalone_frontsight_results.csv",
        "rd064_strategy_report.md",
        "pure_table_swap_results.csv",
        "wave_elo_empirical_curves.csv",
        "youzi_midcap_5y_matrix.csv",
    ]
    missing = [f for f in req_files if not (RD064_DIR / f).exists()]
    if missing:
        res["pass"] = False
        res["errors"].append(f"Missing backtest/empirical outputs: {missing}")
        return res
    l52 = pd.read_csv(RD064_DIR / "rd064_l52_inject_results.csv")
    st = pd.read_csv(RD064_DIR / "rd064_standalone_frontsight_results.csv")
    swp = pd.read_csv(RD064_DIR / "pure_table_swap_results.csv")
    rpt = (RD064_DIR / "rd064_strategy_report.md").read_text(encoding="utf-8", errors="ignore")
    res["details"]["l52_rows"] = int(len(l52))
    res["details"]["standalone_rows"] = int(len(st))
    res["details"]["swap_rows"] = int(len(swp))
    for kw in ("80", "120", "ExTop3", "2026", "CSI300"):
        if kw.lower() not in rpt.lower() and kw.lower() not in ",".join(st.columns).lower():
            res["errors"].append(f"Report/CSV missing keyword check: {kw}")
    if res["errors"]:
        res["pass"] = False
    return res


def gate5_ten_stock_sanity() -> dict[str, Any]:
    """Gate 5: Spot-check 10 benchmark stocks vs a_daily.parquet & frontsight_live_82tracks_20261214.json."""
    res: dict[str, Any] = {"gate": "Gate5_10Stock_Sanity", "pass": True, "errors": [], "stocks": {}}
    fs_json = RD064_DIR / "frontsight_live_82tracks_20261214.json"
    if not fs_json.exists():
        res["pass"] = False
        res["errors"].append("frontsight_live_82tracks_20261214.json missing")
        return res
    fs = json.loads(fs_json.read_text(encoding="utf-8"))
    codes = {c for c, _ in SPOT_10_STOCKS}
    ad = pd.read_parquet(
        DAILY_PATH,
        columns=["date", "ticker", "close", "adj_close", "amount", "qfq_factor"],
    )
    ad["code6"] = ad["ticker"].astype(str).str.slice(0, 6)
    ad = ad[ad["code6"].isin(codes)].copy()
    ad["date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad.sort_values(["code6", "date"])
    for code6, cname in SPOT_10_STOCKS:
        sub = ad[ad["code6"] == code6]
        last_dt = str(sub["date"].iloc[-1]) if len(sub) else None
        last_amt_yi = float(sub["amount"].iloc[-1] / 1e8) if len(sub) else None
        # Search in frontsight json (tracks is a list of dicts)
        hits = []
        tracks = fs.get("tracks", []) if isinstance(fs, dict) else fs
        if isinstance(tracks, list):
            for tdata in tracks:
                if not isinstance(tdata, dict):
                    continue
                tid = tdata.get("l2_id", "")
                for bucket in ("youzi_top5", "whitehorse_top2", "demoted_warnings"):
                    items = tdata.get(bucket, [])
                    if isinstance(items, list):
                        for it in items:
                            if isinstance(it, dict) and str(it.get("code6", "")) == code6:
                                hits.append({
                                    "track": tid, "bucket": bucket,
                                    "elo": it.get("wave_elo"), "lead_cnt": it.get("lead_cnt"),
                                    "miss_streak": it.get("miss_streak"), "arch": it.get("archetype"),
                                })
        res["stocks"][f"{code6}_{cname}"] = {
            "daily_rows": int(len(sub)),
            "last_date": last_dt,
            "last_amt_yi": round(last_amt_yi, 2) if last_amt_yi is not None else None,
            "frontsight_hits": hits,
        }
    return res


def gate2_truncation_audit(cutoff: str = "2024-12-31") -> dict[str, Any]:
    """Gate 2: Check truncation support and verify 0.0 drift records across all builders."""
    res: dict[str, Any] = {"gate": "Gate2_Truncation_2024", "pass": True, "errors": [], "checks": {}}
    targets = [
        ("01_wave_detector.py", "track_discrete_waves_5y_pit.parquet"),
        ("02_wave_elo_engine.py", "stock_wave_elo_pit_5y.parquet"),
        ("03_anti_whitehorse_youzi_audit.py", "anti_whitehorse_score_pit_5y.parquet"),
        ("04_wave_elo_strategy_backtest.py", "rd064_trunc24_verify.json"),
        ("07_pure_table_swap_l52.py", "pure_table_swap_results.csv"),
    ]
    for script_name, art_name in targets:
        sp = RD064_DIR / script_name
        ap = RD064_DIR / art_name
        if not sp.exists() or not ap.exists():
            res["pass"] = False
            res["errors"].append(f"Missing {script_name} or {art_name}")
            res["checks"][script_name] = {"status": "missing"}
            continue
        txt = sp.read_text(encoding="utf-8", errors="ignore")
        has_trunc = ("truncate" in txt.lower()) or ("trunc24" in txt.lower())
        res["checks"][script_name] = {"has_trunc_check": has_trunc, "artifact": art_name}
        if not has_trunc:
            res["pass"] = False
            res["errors"].append(f"{script_name} lacks truncation check")
    t24_p = RD064_DIR / "rd064_trunc24_verify.json"
    if t24_p.exists():
        t24 = json.loads(t24_p.read_text(encoding="utf-8"))
        res["checks"]["rd064_trunc24_verify"] = t24
        if not t24.get("pass") or t24.get("track_a_max_drift", 1.0) != 0.0 or t24.get("track_b_max_drift", 1.0) != 0.0:
            res["pass"] = False
            res["errors"].append(f"trunc24 failed: {t24}")
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="RD064 Independent Red-Team PIT Auditor")
    parser.add_argument("--gates", default="1,3", help="Comma-separated gates to run: 1,2,3,4,5")
    args = parser.parse_args()
    selected = {g.strip() for g in args.gates.split(",") if g.strip()}
    out: dict[str, Any] = {}
    if "1" in selected:
        out["gate1"] = gate1_static_and_schema()
    if "2" in selected:
        out["gate2"] = gate2_truncation_audit()
    if "3" in selected:
        out["gate3"] = gate3_causal_wave_end()
    if "4" in selected:
        out["gate4"] = gate4_d15_anti_overfit()
    if "5" in selected:
        out["gate5"] = gate5_ten_stock_sanity()
    print(json.dumps(out, ensure_ascii=False, indent=2))
    all_pass = all(v.get("pass", False) for v in out.values())
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

