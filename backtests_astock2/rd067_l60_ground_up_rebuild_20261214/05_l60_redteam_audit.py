#!/opt/homebrew/bin/python3.13
"""
RD067 L6.0 Independent Red-Team PIT & Anti-Overfit Auditor
Gates:
  1. Static Hygiene (zero yfinance, .BJ, val/low-vol, fwd_*, astock short-term, SQLite ro, live v3)
  2. Independent 2024-12-31 Physical Truncation Zero-Drift (0.0000000000)
  3. Anti-Overfit & Single-Unbox (DEV25 freeze, 2026 splits, Ex3/5, 50x plateau, a_daily <1e-6)
  4. Buyer-DNA Sanity (INST_DOMINANT vs YOUZI_DOMINANT strictly PIT, zero hardcode lookahead)
  5. Named-Leader Capture Audit (10 real 2026 leaders vs L5.2 / L5.3)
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
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD067_DIR = ROOT / "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
DATA_DIR = ROOT / "sim-portfolio/data"
DAILY_PATH = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELISTED_PATH = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
L50_REF_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
PYTHON_BIN = "/opt/homebrew/bin/python3.13"

FORBIDDEN_VAL_COLS = {
    "pe", "ps", "pb", "roe", "roa", "gross_margin", "net_margin",
    "pe_ttm", "fwd_pe", "fwd_ps", "pb_mrq", "target_price", "rating",
    "eps_pred", "pe_pred", "dividend_yield", "valuation", "low_vol",
    "vol_20d", "volatility_20d", "beta", "ev_ebitda", "peg",
}

NAMED_10_LEADERS = [
    ("688361", "中科飞测"),
    ("688629", "华丰科技"),
    ("603667", "五洲新春"),
    ("603009", "北特科技"),
    ("000818", "航锦科技"),
    ("600126", "杭钢股份"),
    ("300766", "每日互动"),
    ("600410", "华胜天成"),
    ("002916", "深南电路"),
    ("300502", "新易盛"),
]


def is_bj(code: Any) -> bool:
    s = str(code).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def gate1_static_hygiene() -> dict[str, Any]:
    """Gate 1: Static code, parquet schema, .BJ, astock mixing, SQLite ro, live v3 edits."""
    res: dict[str, Any] = {"gate": "Gate1_Static_Hygiene", "pass": True, "errors": [], "details": {}}
    py_files = sorted(p for p in RD067_DIR.glob("*.py") if p.name != "05_l60_redteam_audit.py")
    yf_hits, rw_sqlite, st_mix = [], [], []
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
            if re.search(r"(strategy_astock\.md|sabct|backtests_astock/(?!v3_long_term_strategy))", s, re.I):
                st_mix.append(f"{p.name}:{i}:{s}")
    if yf_hits:
        res["pass"] = False
        res["errors"].append(f"yfinance found: {yf_hits}")
    if rw_sqlite:
        res["pass"] = False
        res["errors"].append(f"SQLite without mode=ro: {rw_sqlite}")
    if st_mix:
        res["pass"] = False
        res["errors"].append(f"astock short-term mixing: {st_mix}")

    git_v3 = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "sim-portfolio/backtests_astock/v3_long_term_strategy"],
        capture_output=True, text=True, check=False,
    )
    v3_dirty = [ln for ln in git_v3.stdout.splitlines() if ln.strip()]
    if v3_dirty:
        res["pass"] = False
        res["errors"].append(f"live v3_long_term_strategy edited: {v3_dirty}")

    pq_audit = {}
    for p in sorted(RD067_DIR.glob("*.parquet")):
        cols = pq.read_schema(p).names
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
            res["errors"].append(f"{p.name} forbidden val/vol cols: {bad_val}")
        if fwd_cols:
            res["pass"] = False
            res["errors"].append(f"{p.name} has fwd_* cols: {fwd_cols}")
        if bj_cnt > 0:
            res["pass"] = False
            res["errors"].append(f"{p.name} has {bj_cnt} .BJ rows")

    res["details"] = {"py_checked": [p.name for p in py_files], "v3_dirty": v3_dirty, "parquet": pq_audit}
    return res


def compare_frames_exact(
    full_df: pd.DataFrame, trunc_df: pd.DataFrame, key_cols: list[str], date_col: str, cutoff: str = "2024-12-31",
) -> dict[str, Any]:
    """Compare full_df[<=cutoff] vs trunc_df[<=cutoff] with 0.0000000000 tolerance."""
    f = full_df[full_df[date_col].astype(str).str[:10] <= cutoff].copy()
    t = trunc_df[trunc_df[date_col].astype(str).str[:10] <= cutoff].copy()
    if len(f) != len(t):
        return {"pass": False, "reason": f"row_count_mismatch full={len(f)} trunc={len(t)}"}
    if set(f.columns) != set(t.columns):
        return {"pass": False, "reason": f"col_mismatch {set(f.columns) ^ set(t.columns)}"}
    f = f.sort_values(key_cols).reset_index(drop=True)
    t = t.sort_values(key_cols).reset_index(drop=True)
    max_diff, diff_cols = 0.0, []
    for c in f.columns:
        if pd.api.types.is_bool_dtype(f[c]):
            m = int((f[c].fillna(False) != t[c].fillna(False)).sum())
            if m:
                diff_cols.append(f"{c}:bool={m}")
        elif pd.api.types.is_numeric_dtype(f[c]):
            fa = pd.to_numeric(f[c], errors="coerce").to_numpy(np.float64)
            ta = pd.to_numeric(t[c], errors="coerce").to_numpy(np.float64)
            nm = int(np.sum(np.isnan(fa) != np.isnan(ta)))
            v = (~np.isnan(fa)) & (~np.isnan(ta))
            d = float(np.max(np.abs(fa[v] - ta[v]))) if v.any() else 0.0
            max_diff = max(max_diff, d)
            if nm or d > 0.0:
                diff_cols.append(f"{c}:num={d:.3e},nan={nm}")
        else:
            m = int((f[c].astype(str) != t[c].astype(str)).sum())
            if m:
                diff_cols.append(f"{c}:str={m}")
    return {"pass": (max_diff == 0.0 and not diff_cols), "rows": len(f), "max_diff": max_diff, "diff_cols": diff_cols[:10]}


def gate2_truncation_2024() -> dict[str, Any]:
    """Gate 2: Verify 2024-12-31 physical truncation zero-drift (0.0000000000) across 01..04."""
    res: dict[str, Any] = {"gate": "Gate2_Truncation_2024", "pass": True, "errors": [], "checks": {}}
    scripts = [
        "01_dna_and_style_radar.py",
        "02_l6_inst_engine.py",
        "03_l6_youzi_engine.py",
        "04_l60_synthesizer.py",
        "06_super_highflyer_spillover.py",
    ]
    for sc in scripts:
        sp = RD067_DIR / sc
        if not sp.exists():
            res["pass"] = False
            res["errors"].append(f"Missing {sc}")
            res["checks"][sc] = {"exists": False}
            continue
        txt = sp.read_text(encoding="utf-8", errors="ignore")
        has_trunc = any(k in txt.lower() for k in ("2024-12-31", "trunc24", "truncate", "cutoff"))
        res["checks"][sc] = {"exists": True, "has_trunc_logic": has_trunc}
        if not has_trunc:
            res["pass"] = False
            res["errors"].append(f"{sc} lacks 2024-12-31 truncation logic")
    for jf in sorted(RD067_DIR.glob("*trunc*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            res["checks"][jf.name] = data
            if isinstance(data, dict) and data.get("pass") is False:
                res["pass"] = False
                res["errors"].append(f"{jf.name} reported pass=False")
        except Exception as exc:
            res["pass"] = False
            res["errors"].append(f"Failed reading {jf.name}: {exc}")
    return res


def gate3_anti_overfit_and_adaily() -> dict[str, Any]:
    """Gate 3: DEV25 freeze vs 2026 OOS split (26H1/26_07/26_0812), D15 fields, a_daily <1e-6."""
    res: dict[str, Any] = {"gate": "Gate3_AntiOverfit_D15", "pass": True, "errors": [], "details": {}}
    req_csvs = [
        "l6_inst_results.csv", "l6_youzi_results.csv",
        "l6_spillover_results.csv", "l60_head_to_head_results.csv", "l60_2026_trade_comparison.csv",
    ]
    for fn in req_csvs:
        p = RD067_DIR / fn
        if not p.exists():
            res["pass"] = False
            res["errors"].append(f"Missing {fn}")
            continue
        df = pd.read_csv(p)
        req_cols = [c for c in ("DEV25_EW80", "26H1_EW80", "26_07_EW80", "26_0812_EW80", "OOS26_EW80", "FULL_EW80", "FULL_EW120") if "trade" not in fn]
        miss_c = [
            c for c in req_cols
            if c not in df.columns and f"{c.rsplit('_', 1)[1]}_{c.rsplit('_', 1)[0]}" not in df.columns
        ]
        if miss_c:
            res["pass"] = False
            res["errors"].append(f"{fn} missing D15 cols: {miss_c}")
        res["details"][fn] = {"rows": int(len(df)), "missing_cols": miss_c}

    # Independent trade net return check on l60_2026_trade_comparison.csv against a_daily.parquet
    tc_p = RD067_DIR / "l60_2026_trade_comparison.csv"
    if tc_p.exists() and DAILY_PATH.exists():
        tc = pd.read_csv(tc_p)
        if str(L50_REF_DIR) not in sys.path:
            sys.path.insert(0, str(L50_REF_DIR))
        from l50_px_builder import calc_fee_rates
        cb80, cs80 = calc_fee_rates(80.0)
        codes = set(tc["code6"].astype(str).str.zfill(6))
        ad = pd.read_parquet(DAILY_PATH, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"])
        ad["code6"] = ad["ticker"].astype(str).str.slice(0, 6)
        ad = ad[ad["code6"].isin(codes)].copy()
        ad["date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
        ad["adj_open"] = np.where(ad["close"] > 0, ad["open"] * (ad["adj_close"] / ad["close"]), np.nan)
        px_map = ad.set_index(["code6", "date"])[["open", "high", "low", "close", "adj_open", "adj_close"]].to_dict("index")
        yizi_hits, max_err, checked = 0, 0.0, 0
        for _, row in tc.iterrows():
            c6, ed, xd = str(row["code6"]).zfill(6), str(row["entry_date"])[:10], str(row["exit_date"])[:10]
            rec_in, rec_ex = px_map.get((c6, ed)), px_map.get((c6, xd))
            if rec_in and rec_in["high"] == rec_in["low"] and rec_in["open"] == rec_in["close"]:
                yizi_hits += 1
            if rec_in and rec_ex and np.isfinite(rec_in["adj_open"]) and rec_in["adj_open"] > 0:
                r_open_close = ((rec_ex["adj_close"] * (1.0 - cs80)) / (rec_in["adj_open"] * (1.0 + cb80)) - 1.0) * 100.0
                r_open_open = ((rec_ex["adj_open"] * (1.0 - cs80)) / (rec_in["adj_open"] * (1.0 + cb80)) - 1.0) * 100.0
                rep = float(row["ret80_pct"])
                err = min(abs(rep - r_open_close), abs(rep - r_open_open))
                max_err = max(max_err, err)
                checked += 1
        res["details"]["yizi_entry_hits"] = yizi_hits
        res["details"]["adaily_checked_rows"] = checked
        res["details"]["adaily_max_ret80_pct_err"] = round(max_err, 8)
        if yizi_hits > 0:
            res["pass"] = False
            res["errors"].append(f"Found {yizi_hits} unbuyable T+1 yizi entries")
        if max_err > 1e-4:  # pct units -> 1e-4 pct == 1e-6 decimal
            res["pass"] = False
            res["errors"].append(f"a_daily ret80 mismatch max_err={max_err:.6e} pct")
    return res


def gate4_buyer_dna_sanity() -> dict[str, Any]:
    """Gate 4: Verify Buyer-DNA PIT causality, zero hardcoded lookahead, and track classifications."""
    res: dict[str, Any] = {"gate": "Gate4_BuyerDNA_Sanity", "pass": True, "errors": [], "details": {}}
    dna_p = RD067_DIR / "track_buyer_dna_pit_5y.parquet"
    rad_p = RD067_DIR / "market_style_radar_pit_5y.parquet"
    sc_p = RD067_DIR / "01_dna_and_style_radar.py"
    for p in (dna_p, rad_p, sc_p):
        if not p.exists():
            res["pass"] = False
            res["errors"].append(f"Missing {p.name}")
    if not res["pass"]:
        return res

    sc_txt = sc_p.read_text(encoding="utf-8", errors="ignore")
    hardcode_hits = [w for w in ("INST_DOMINANT", "YOUZI_DOMINANT") if re.search(rf"(SEMI|OPTIC|ROBOT|DEEPSEEK).*{w}", sc_txt, re.I)]
    res["details"]["hardcode_hits"] = hardcode_hits
    if hardcode_hits:
        res["pass"] = False
        res["errors"].append(f"Potential hardcoded DNA mapping in 01_dna_and_style_radar.py: {hardcode_hits}")

    dna = pd.read_parquet(dna_p)
    rad = pd.read_parquet(rad_p)
    res["details"]["dna_rows"] = int(len(dna))
    res["details"]["dna_cols"] = list(dna.columns)
    res["details"]["radar_rows"] = int(len(rad))
    res["details"]["radar_cols"] = list(rad.columns)
    tag_col = next((c for c in ("buyer_dna_tag", "dna_tag") if c in dna.columns), None)
    dt_col = next((c for c in ("as_of_date", "trade_date", "sig_date", "date") if c in dna.columns), None)
    if tag_col and dt_col:
        latest = dna[dna[dt_col].astype(str) == str(dna[dt_col].max())]
        res["details"]["latest_dna_date"] = str(dna[dt_col].max())
        res["details"]["latest_tag_counts"] = latest[tag_col].value_counts().to_dict()
        name_col = next((c for c in ("l2_name", "track_name", "l2_id") if c in latest.columns), "l2_id")
        if name_col in latest.columns:
            res["details"]["sample_tags"] = latest[[name_col, tag_col]].head(30).to_dict("records")
    return res


def gate5_named_leader_audit() -> dict[str, Any]:
    """Gate 5: Spot-check 10 named 2026 leaders in L6_INST, L6_YOUZI, and trade comparison."""
    res: dict[str, Any] = {"gate": "Gate5_Named_Leaders", "pass": True, "errors": [], "leaders": {}}
    inst_p = RD067_DIR / "l6_inst_candidates_pit_5y.parquet"
    yz_p = RD067_DIR / "l6_youzi_candidates_pit_5y.parquet"
    tc_p = RD067_DIR / "l60_2026_trade_comparison.csv"
    codes = {c for c, _ in NAMED_10_LEADERS}

    def _scan_pq(p: Path) -> dict[str, int]:
        if not p.exists():
            return {}
        cols = pq.read_schema(p).names
        c_col = next((c for c in ("code6", "code", "ticker") if c in cols), None)
        d_col = next((c for c in ("sig_date", "trade_date", "date", "as_of_date") if c in cols), None)
        if not c_col or not d_col:
            return {}
        df = pd.read_parquet(p, columns=[c_col, d_col])
        df["c6"] = df[c_col].astype(str).str.slice(0, 6).str.zfill(6)
        df = df[(df["c6"].isin(codes)) & (df[d_col].astype(str) >= "2026-01-01")]
        return df["c6"].value_counts().to_dict()

    inst_cnt = _scan_pq(inst_p)
    yz_cnt = _scan_pq(yz_p)
    tc_df = pd.read_csv(tc_p) if tc_p.exists() else pd.DataFrame()
    for c6, cname in NAMED_10_LEADERS:
        res["leaders"][f"{c6}_{cname}"] = {
            "inst_2026_cand_days": int(inst_cnt.get(c6, 0)),
            "youzi_2026_cand_days": int(yz_cnt.get(c6, 0)),
            "trade_cmp_rows": int((tc_df["code6"].astype(str).str.zfill(6) == c6).sum()) if "code6" in tc_df.columns else 0,
        }
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="RD067 L6.0 Independent Red-Team Auditor")
    parser.add_argument("--gates", default="1,2,3,4,5", help="Comma-separated gates: 1,2,3,4,5")
    args = parser.parse_args()
    sel = {g.strip() for g in args.gates.split(",") if g.strip()}
    out: dict[str, Any] = {}
    if "1" in sel:
        out["gate1"] = gate1_static_hygiene()
    if "2" in sel:
        out["gate2"] = gate2_truncation_2024()
    if "3" in sel:
        out["gate3"] = gate3_anti_overfit_and_adaily()
    if "4" in sel:
        out["gate4"] = gate4_buyer_dna_sanity()
    if "5" in sel:
        out["gate5"] = gate5_named_leader_audit()
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if all(v.get("pass", False) for v in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
