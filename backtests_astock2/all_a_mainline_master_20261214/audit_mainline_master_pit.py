#!/opt/homebrew/bin/python3.13
"""
Thread 4 Independent Adversarial Red-Team Auditor & 5Y Strict PIT Backtest Validator
Outputs:
  - Detailed audit summary JSON (optional) & stdout + AUDIT_REPORT_20261214.md
Zero yfinance, SQLite ?mode=ro only, zero valuation filters.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
WORK_DIR = ROOT / "sim-portfolio/backtests_astock2/all_a_mainline_master_20261214"
MASTER_DIR = ROOT / "sim-portfolio/data/mainline_master"
DATA_DIR = ROOT / "sim-portfolio/data"
OPS_CLI = ROOT / "sim-portfolio/scripts/mainline_master_ops.py"
PYTHON_BIN = "/opt/homebrew/bin/python3.13"

TAX_V1 = WORK_DIR / "mainline_taxonomy_v1.json"
TAX_L3 = WORK_DIR / "mainline_taxonomy_l3_fine.json"
OVERRIDES_PATH = MASTER_DIR / "buwen_mainline_overrides.json"
PIT_5Y_PATH = MASTER_DIR / "all_a_mainline_pit_5y.parquet"
LIVE_PQ_PATH = MASTER_DIR / "all_a_mainline_live_master.parquet"
LIVE_JSON_PATH = MASTER_DIR / "all_a_mainline_live_master.json"
REGIME_PATH = MASTER_DIR / "mainline_wave_regime_pit.parquet"
CORR_ST_PATH = MASTER_DIR / "stock_track_3d_corr_pit.parquet"
CORR_TT_PATH = MASTER_DIR / "track_track_3d_corr_pit.parquet"
SW_PATH = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
KPL_PATH = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"

FORBIDDEN_VALUATION_COLS = {
    "pe", "ps", "pb", "roe", "roa", "gross_margin", "net_margin",
    "pe_ttm", "fwd_pe", "fwd_ps", "pb_mrq", "target_price", "rating",
    "eps_pred", "pe_pred", "dividend_yield", "valuation",
}

def is_bj_code(code6: str) -> bool:
    c = str(code6).strip()
    return c.startswith(("8", "4", "92")) or c.endswith(".BJ")

def load_daily_market() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Load full A-share (active + delisted, zero .BJ) daily return matrix and CSI300."""
    cols = ["date", "ticker", "open", "high", "low", "close", "qfq_factor"]
    ad = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=cols)
    dl = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=cols)
    ad["is_delisted_src"] = False
    dl["is_delisted_src"] = True
    df = pd.concat([ad, dl], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[df["date"] >= "2020-01-01"].copy()
    df = df[~df["ticker"].astype(str).str.endswith(".BJ")].copy()
    df["code6"] = df["ticker"].astype(str).str.slice(0, 6)
    df = df[~df["code6"].str.startswith(("8", "4", "92"))].copy()
    df = df.sort_values(["code6", "date", "is_delisted_src"]).drop_duplicates(
        ["code6", "date"], keep="first"
    )
    df["adj_c"] = df["close"] / df["qfq_factor"].replace(0, np.nan)
    df["adj_o"] = df["open"] / df["qfq_factor"].replace(0, np.nan)
    df["prev_adj_c"] = df.groupby("code6")["adj_c"].shift(1)
    df["prev_c"] = df.groupby("code6")["close"].shift(1)
    df["ret"] = df["adj_c"] / df["prev_adj_c"] - 1.0
    df["open_ret"] = df["adj_o"] / df["prev_adj_c"] - 1.0
    df["is_20cm"] = df["code6"].str.startswith(("30", "68"))
    lim = np.where(df["is_20cm"], 0.195, 0.095)
    df["is_halt"] = (df["open"] <= 0) | (df["close"] <= 0) | df["ret"].isna()
    df["is_yizi"] = (
        (~df["is_halt"]) & (df["open"] == df["high"]) & (df["high"] == df["low"])
        & (df["open_ret"] >= lim - 0.002)
    )
    df["is_zt"] = (~df["is_halt"]) & (df["ret"] >= lim)
    df["ret_clean"] = df["ret"].where(~df["is_halt"], np.nan).clip(-0.30, 0.30)
    # CSI 300 daily returns (policy_bottom + rd049 recent fill)
    pb = pd.read_parquet(
        DATA_DIR / "v3_deps/policy_bottom_daily_pit_2016_2026.parquet",
        columns=["date", "csi300_cc_ret"],
    )
    pb["date"] = pd.to_datetime(pb["date"]).dt.strftime("%Y-%m-%d")
    csi = dict(zip(pb["date"], pb["csi300_cc_ret"].astype(float)))
    rd_path = DATA_DIR / "rd049_index_kline_cache.json"
    if rd_path.exists():
        rd = json.loads(rd_path.read_text()).get("sh000300", {})
        if isinstance(rd, dict):
            dts = sorted(rd.keys())
            prev_cl = None
            for d in dts:
                cl = float(rd[d]["close"]) if isinstance(rd[d], dict) else float(rd[d])
                if prev_cl and d not in csi:
                    csi[d] = cl / prev_cl - 1.0
                prev_cl = cl
    return df, dl, csi


def compile_kw_pattern(kw: str) -> re.Pattern[str]:
    if kw.startswith("RAW:"):
        return re.compile(kw[4:], re.IGNORECASE)
    if re.match(r"^[A-Za-z0-9\-\+\./\s]+$", kw):
        return re.compile(r"(?<![A-Za-z0-9])" + re.escape(kw) + r"(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(re.escape(kw))


def audit_check2_universe_and_redlines() -> dict[str, Any]:
    """Audit 2: Universe (delisted, 0 BJ), zero yfinance/valuation, nulls<5%, ranks, weights."""
    res: dict[str, Any] = {"name": "Audit2_Universe_Redlines", "pass": True, "errors": [], "metrics": {}}
    # 2.1 Code scan across WORK_DIR + OPS_CLI
    py_files = sorted(WORK_DIR.glob("*.py")) + ([OPS_CLI] if OPS_CLI.exists() else [])
    yf_hits, rw_sqlite = [], []
    for pf in py_files:
        if pf.name == "audit_mainline_master_pit.py":
            continue
        txt = pf.read_text(encoding="utf-8", errors="ignore")
        for idx, ln in enumerate(txt.splitlines(), 1):
            st = ln.strip()
            if st.startswith("#"):
                continue
            if re.search(r"\bimport\s+yfinance\b|\bfrom\s+yfinance\b", st):
                yf_hits.append(f"{pf.name}:{idx}")
            if "sqlite3.connect(" in st and "mode=ro" not in st:
                rw_sqlite.append(f"{pf.name}:{idx}")
    res["metrics"]["scripts_scanned"] = len(py_files)
    res["metrics"]["yfinance_hits"] = yf_hits
    res["metrics"]["sqlite_missing_ro"] = rw_sqlite
    if yf_hits:
        res["pass"] = False
        res["errors"].append(f"yfinance found: {yf_hits}")
    if rw_sqlite:
        res["pass"] = False
        res["errors"].append(f"sqlite without mode=ro: {rw_sqlite}")

    # 2.2 Check 5Y PIT master table
    pit = pd.read_parquet(PIT_5Y_PATH)
    tax = json.loads(TAX_V1.read_text())
    valid_l1 = {m["l1_id"] for m in tax["mainlines"]}
    valid_l2 = {s["l2_id"]: m["l1_id"] for m in tax["mainlines"] for s in m["subsectors"]}
    bad_val_cols = [c for c in pit.columns if c.lower() in FORBIDDEN_VALUATION_COLS]
    bj_rows = int(pit["code6"].astype(str).str.match(r"^(8|4|92)").sum())
    bad_code6 = int((~pit["code6"].astype(str).str.match(r"^\d{6}$")).sum())
    delist_cnt = int(pit.loc[pit["is_delisted"] == True, "code6"].nunique()) if "is_delisted" in pit.columns else 0
    null_rates = {c: round(float(pit[c].isna().mean()), 5) for c in pit.columns}
    high_null_cols = {c: v for c, v in null_rates.items() if v >= 0.05}
    # Contiguous rank_in_l1 and rank_in_l2
    bad_r1, bad_r2 = 0, 0
    for (_, _), g in pit.groupby(["as_of_date", "l1_id"], sort=False):
        vals = np.sort(g["rank_in_l1"].to_numpy())
        if len(vals) == 0 or not np.array_equal(vals, np.arange(1, len(vals) + 1)):
            bad_r1 += 1
    for (_, _), g in pit.groupby(["as_of_date", "l2_id"], sort=False):
        vals = np.sort(g["rank_in_l2"].to_numpy())
        if len(vals) == 0 or not np.array_equal(vals, np.arange(1, len(vals) + 1)):
            bad_r2 += 1
    # Weight sum == 1.0 per (as_of_date, code6)
    wsum = pit.groupby(["as_of_date", "code6"])["stock_ml_weight"].sum()
    bad_w = int(((wsum - 1.0).abs() > 1e-3).sum())
    dup_pk = int(pit.duplicated(["as_of_date", "code6", "l1_id", "l2_id"]).sum())
    bad_l1 = int((~pit["l1_id"].isin(valid_l1)).sum())
    bad_l2 = int((~pit["l2_id"].isin(valid_l2)).sum())
    res["metrics"].update({
        "pit_rows": int(len(pit)), "pit_dates": int(pit["as_of_date"].nunique()),
        "pit_date_min": str(pit["as_of_date"].min()), "pit_date_max": str(pit["as_of_date"].max()),
        "pit_unique_codes": int(pit["code6"].nunique()), "pit_delisted_codes": delist_cnt,
        "pit_bj_rows": bj_rows, "pit_bad_code6": bad_code6, "pit_bad_val_cols": bad_val_cols,
        "pit_high_null_cols": high_null_cols, "pit_bad_rank_in_l1_groups": bad_r1,
        "pit_bad_rank_in_l2_groups": bad_r2, "pit_bad_weight_sum_groups": bad_w,
        "pit_dup_pk": dup_pk, "pit_bad_l1": bad_l1, "pit_bad_l2": bad_l2,
        "pit_l1_covered": int(pit["l1_id"].nunique()), "pit_l2_covered": int(pit["l2_id"].nunique()),
    })
    for cond, msg in [
        (len(bad_val_cols) > 0, f"Forbidden valuation cols: {bad_val_cols}"),
        (bj_rows > 0, f"BJ rows found: {bj_rows}"),
        (bad_code6 > 0, f"Invalid code6 rows: {bad_code6}"),
        (delist_cnt < 100, f"Too few delisted codes: {delist_cnt}"),
        (len(high_null_cols) > 0, f"Null rate >=5%: {high_null_cols}"),
        (bad_r1 > 0, f"Non-contiguous rank_in_l1 groups: {bad_r1}"),
        (bad_r2 > 0, f"Non-contiguous rank_in_l2 groups: {bad_r2}"),
        (bad_w > 0, f"stock_ml_weight sum != 1.0 groups: {bad_w}"),
        (dup_pk > 0, f"Duplicate PK rows: {dup_pk}"),
        (bad_l1 > 0 or bad_l2 > 0, f"Invalid L1/L2 ids: {bad_l1}/{bad_l2}"),
        (int(pit["as_of_date"].nunique()) != 72, f"Expected 72 dates, got {pit['as_of_date'].nunique()}"),
    ]:
        if cond:
            res["pass"] = False
            res["errors"].append(msg)
    return res


def audit_check2_extra_tables(res: dict[str, Any]) -> dict[str, Any]:
    """Validate live master, 3D cross-corr tables, wave regime, and CLI."""
    for tag, path in [
        ("live_pq", LIVE_PQ_PATH), ("regime", REGIME_PATH),
        ("corr_st", CORR_ST_PATH), ("corr_tt", CORR_TT_PATH),
    ]:
        if not path.exists():
            res["pass"] = False
            res["errors"].append(f"Missing required artifact: {path.name}")
            continue
        df = pd.read_parquet(path)
        bad_v = [c for c in df.columns if c.lower() in FORBIDDEN_VALUATION_COLS]
        bj = int(df["code6"].astype(str).str.match(r"^(8|4|92)").sum()) if "code6" in df.columns else 0
        high_n = {c: round(float(df[c].isna().mean()), 5) for c in df.columns if df[c].isna().mean() >= 0.05}
        res["metrics"][f"{tag}_shape"] = list(df.shape)
        res["metrics"][f"{tag}_bj"] = bj
        res["metrics"][f"{tag}_high_null"] = high_n
        if bad_v:
            res["pass"] = False
            res["errors"].append(f"{tag} valuation cols: {bad_v}")
        if bj > 0:
            res["pass"] = False
            res["errors"].append(f"{tag} has {bj} BJ rows")
        if tag == "live_pq" and len(df) < 5100:
            res["pass"] = False
            res["errors"].append(f"live_pq too few active stocks: {len(df)}")
        if tag in ("regime", "corr_st", "corr_tt") and df["as_of_date"].nunique() != 72:
            res["pass"] = False
            res["errors"].append(f"{tag} dates={df['as_of_date'].nunique()} != 72")
    # CLI check
    if OPS_CLI.exists():
        cli_ok = {}
        for subcmd in [["stats"], ["stock", "300949"], ["mainline", "机器人", "--top", "10"], ["pit", "--date", "2024-12-31", "--code", "000818"], ["regime", "--mainline", "机器人"]]:
            cp = subprocess.run([PYTHON_BIN, str(OPS_CLI), *subcmd], capture_output=True, text=True, timeout=60)
            cli_ok[" ".join(subcmd)] = cp.returncode
            if cp.returncode != 0:
                res["pass"] = False
                res["errors"].append(f"CLI failed ({' '.join(subcmd)}): {cp.stderr[:200]}")
        res["metrics"]["cli_exit_codes"] = cli_ok
    return res


GOLDEN_BENCHMARKS = [
    # (code6, name, group, live_must_have_l1, live_must_not_l1, live_not_t1_l1, hist_2021_2023_expect_any)
    ("300949", "奥雅股份", "robotics_core", ["ML_HUMANOID_ROBOT"], [], [], None),
    ("001232", "嘉立创", "robotics_core_dual", ["ML_HUMANOID_ROBOT"], [], [], None),
    ("300258", "精锻科技", "robotics_core_dual", ["ML_HUMANOID_ROBOT"], [], [], ["ML_AUTO_EV_AD", "ML_CNC_MACHINERY"]),
    ("003033", "征和工业", "robotics_core", ["ML_HUMANOID_ROBOT"], [], [], None),
    ("603667", "五洲新春", "robotics_core", ["ML_HUMANOID_ROBOT"], [], [], ["ML_CNC_MACHINERY", "ML_AUTO_EV_AD", "ML_SOLAR_WIND"]),
    ("603009", "北特科技", "robotics_core", ["ML_HUMANOID_ROBOT"], [], [], ["ML_AUTO_EV_AD"]),
    ("688787", "海天瑞声", "robotics_core_dual", ["ML_HUMANOID_ROBOT"], [], [], ["ML_DEEPSEEK_AI_APP", "ML_DOMESTIC_AI_HUAWEI"]),
    ("605488", "福莱新材", "robotics_core", ["ML_HUMANOID_ROBOT"], [], [], None),
    ("002050", "三花智控", "robotics_auto_dual", ["ML_HUMANOID_ROBOT"], [], [], ["ML_AUTO_EV_AD", "ML_APPLIANCE_HOME_TEXTILE"]),
    ("601689", "拓普集团", "robotics_auto_dual", ["ML_HUMANOID_ROBOT"], [], [], ["ML_AUTO_EV_AD"]),
    ("688433", "华曙高科", "3d_print_robotics_dual", ["ML_CNC_MACHINERY", "ML_HUMANOID_ROBOT"], [], [], None),
    ("688333", "铂力特", "3d_print_robotics_dual", ["ML_CNC_MACHINERY", "ML_HUMANOID_ROBOT"], [], [], None),
    ("603486", "科沃斯", "robotics_demote", ["ML_APPLIANCE_HOME_TEXTILE"], [], ["ML_HUMANOID_ROBOT"], ["ML_APPLIANCE_HOME_TEXTILE"]),
    ("300124", "汇川技术", "robotics_demote", ["ML_CNC_MACHINERY"], [], ["ML_HUMANOID_ROBOT"], ["ML_CNC_MACHINERY", "ML_AUTO_EV_AD"]),
    ("000030", "富奥股份", "robotics_demote", ["ML_AUTO_EV_AD"], [], ["ML_HUMANOID_ROBOT"], ["ML_AUTO_EV_AD"]),
    ("002242", "九阳股份", "robotics_exclude", ["ML_APPLIANCE_HOME_TEXTILE"], ["ML_HUMANOID_ROBOT"], [], ["ML_APPLIANCE_HOME_TEXTILE"]),
    ("000818", "航锦科技", "ds_pivot_2025", ["ML_DEEPSEEK_AI_APP"], ["ML_HUMANOID_ROBOT"], [], ["ML_CHEMICAL_MATERIALS", "ML_DEFENSE_MILITARY", "ML_MEMORY_DOMESTIC_IC"]),
    ("600126", "杭钢股份", "ds_pivot_2025", ["ML_DEEPSEEK_AI_APP"], ["ML_HUMANOID_ROBOT"], [], ["ML_CHEMICAL_MATERIALS", "ML_REAL_ESTATE_INFRA_DEBT", "ML_DOMESTIC_AI_HUAWEI", "ML_COAL_OIL_GAS", "ML_SOE_MA_ENV_HYDROGEN"]),
    ("002432", "九安医疗", "ds_pivot_2025", ["ML_DEEPSEEK_AI_APP"], ["ML_HUMANOID_ROBOT"], [], ["ML_MEDTECH_AI_BCI", "ML_INNOVATIVE_PHARMA_CXO"]),
    ("300766", "每日互动", "ds_pivot_2025", ["ML_DEEPSEEK_AI_APP"], ["ML_HUMANOID_ROBOT"], [], None),
    ("600410", "华胜天成", "ds_pivot_2025", ["ML_DEEPSEEK_AI_APP"], ["ML_HUMANOID_ROBOT"], [], None),
    ("300308", "中际旭创", "overseas_ai", ["ML_OVERSEAS_AI_COMPUTE"], ["ML_HUMANOID_ROBOT"], [], ["ML_OVERSEAS_AI_COMPUTE"]),
    ("300476", "胜宏科技", "overseas_ai", ["ML_OVERSEAS_AI_COMPUTE"], ["ML_HUMANOID_ROBOT"], [], None),
    ("300502", "新易盛", "overseas_ai", ["ML_OVERSEAS_AI_COMPUTE"], ["ML_HUMANOID_ROBOT"], [], ["ML_OVERSEAS_AI_COMPUTE"]),
    ("601138", "工业富联", "overseas_ai", ["ML_OVERSEAS_AI_COMPUTE"], ["ML_HUMANOID_ROBOT"], [], None),
    ("688256", "寒武纪", "domestic_ai", ["ML_DOMESTIC_AI_HUAWEI"], [], [], None),
    ("688041", "海光信息", "domestic_ai", ["ML_DOMESTIC_AI_HUAWEI"], [], [], None),
    ("002371", "北方华创", "semi", ["ML_SEMI_EQUIP_MAT_PACK"], [], [], ["ML_SEMI_EQUIP_MAT_PACK"]),
    ("688981", "中芯国际", "semi", ["ML_SEMI_EQUIP_MAT_PACK"], [], [], ["ML_SEMI_EQUIP_MAT_PACK"]),
    ("300750", "宁德时代", "battery", ["ML_SOLID_LITHIUM_BATTERY"], [], [], ["ML_SOLID_LITHIUM_BATTERY"]),
    ("601899", "紫金矿业", "metals_dual", ["ML_COPPER_ALUMINUM"], [], [], ["ML_COPPER_ALUMINUM", "ML_GOLD_PRECIOUS"]),
    ("603993", "洛阳钼业", "metals_dual", ["ML_COPPER_ALUMINUM"], [], [], ["ML_COPPER_ALUMINUM", "ML_RAREEARTH_MINOR_METAL"]),
    ("600118", "中国卫星", "space", ["ML_COMMERCIAL_SPACE"], [], [], ["ML_COMMERCIAL_SPACE", "ML_DEFENSE_MILITARY"]),
    ("603259", "药明康德", "pharma", ["ML_INNOVATIVE_PHARMA_CXO"], [], [], ["ML_INNOVATIVE_PHARMA_CXO"]),
    ("000002", "万科A", "real_estate", ["ML_REAL_ESTATE_INFRA_DEBT"], [], [], ["ML_REAL_ESTATE_INFRA_DEBT"]),
    ("603596", "伯特利", "auto_ad", ["ML_AUTO_EV_AD"], [], [], ["ML_AUTO_EV_AD"]),
    ("002920", "德赛西威", "auto_ad", ["ML_AUTO_EV_AD"], [], [], ["ML_AUTO_EV_AD"]),
]


def audit_check3_golden_benchmarks() -> dict[str, Any]:
    """Audit 3: 37 golden benchmark stocks + historical transition + multi-mainline splits."""
    res: dict[str, Any] = {"name": "Audit3_Golden_Benchmarks", "pass": True, "errors": [], "rows": []}
    pit = pd.read_parquet(PIT_5Y_PATH)
    live_raw = json.loads(LIVE_JSON_PATH.read_text()) if LIVE_JSON_PATH.exists() else {}
    live_map = live_raw.get("stocks", live_raw) if isinstance(live_raw, dict) else {}
    hist_dates = ["2021-12-31", "2022-12-30", "2023-12-29", "2024-12-31", "2025-03-31", "2025-12-31", "2026-12-11"]
    pit_sub = pit[pit["as_of_date"].isin(hist_dates) & pit["code6"].isin([b[0] for b in GOLDEN_BENCHMARKS])]

    for code6, name, grp, must_l1, not_l1, not_t1_l1, hist_exp in GOLDEN_BENCHMARKS:
        lv = live_map.get(code6, {})
        # Support multiple possible live schema shapes cleanly
        lv_mls = lv.get("mainlines") or lv.get("top_mainlines") or lv.get("assignments") or []
        lv_l1s = [m.get("l1_id") for m in lv_mls if isinstance(m, dict)]
        lv_l2s = [m.get("l2_id") for m in lv_mls if isinstance(m, dict)]
        lv_t1_l1s = [
            m.get("l1_id") for m in lv_mls
            if isinstance(m, dict) and str(m.get("core_tier", "")).startswith("T1")
        ]
        # Historical PIT snapshots
        ps = pit_sub[pit_sub["code6"] == code6]
        hist_summary = {}
        for d in ["2021-12-31", "2023-12-29", "2024-12-31", "2025-03-31", "2026-12-11"]:
            ds = ps[ps["as_of_date"] == d].sort_values("stock_ml_rank")
            if len(ds):
                hist_summary[d] = [
                    f"{r['l1_id']}:{r['l2_id']}({r['stock_ml_weight']:.2f},{r['core_tier'][:2]},#{r['rank_in_l1']})"
                    for _, r in ds.iterrows()
                ]
            else:
                hist_summary[d] = []
        # Checks
        stock_errs = []
        for req in must_l1:
            if req not in lv_l1s:
                stock_errs.append(f"live missing required L1={req} (got {lv_l1s})")
        for ban in not_l1:
            if ban in lv_l1s:
                stock_errs.append(f"live contains banned L1={ban} (got {lv_l1s})")
        for nt1 in not_t1_l1:
            if nt1 in lv_t1_l1s:
                stock_errs.append(f"live improperly ranked T1 in {nt1}")
        # Historical transition check for 2025 DeepSeek pivots: must NOT be DeepSeek in 2021-2023!
        if grp == "ds_pivot_2025":
            early = ps[ps["as_of_date"].isin(["2021-12-31", "2022-12-30", "2023-12-29"])]
            if len(early) > 0:
                ds_early = early[early["l1_id"] == "ML_DEEPSEEK_AI_APP"]
                if len(ds_early) > 0 and code6 in ("000818", "600126", "002432"):
                    stock_errs.append(f"lookahead leak: {code6} tagged ML_DEEPSEEK_AI_APP in 2021-2023!")
            if hist_exp and len(early) > 0:
                early_l1s = set(early["l1_id"].unique())
                if not (early_l1s & set(hist_exp)):
                    stock_errs.append(f"2021-2023 expected any of {hist_exp}, got {sorted(early_l1s)}")
        # Check 3D printing dual assignment specifically
        if grp == "3d_print_robotics_dual":
            if "L2_ADV_3D_PRINTING" not in lv_l2s:
                stock_errs.append(f"missing L2_ADV_3D_PRINTING in live (got {lv_l2s})")

        if stock_errs:
            res["pass"] = False
            res["errors"].append(f"{code6} {name}: " + "; ".join(stock_errs))
        res["rows"].append({
            "code6": code6, "name": name, "group": grp,
            "live_mainlines": [
                f"{m.get('l1_id')}:{m.get('l2_id')}({m.get('weight', m.get('stock_ml_weight', 0)):.2f},{str(m.get('core_tier',''))[:2]})"
                for m in lv_mls
            ],
            "hist": hist_summary,
            "ok": len(stock_errs) == 0,
            "errs": stock_errs,
        })
    return res


def audit_check4_independence_vs_sw_kpl() -> dict[str, Any]:
    """Audit 4: Quantify independence & upgrades vs Shenwan 2021 PIT and Kaipanla plates."""
    res: dict[str, Any] = {"name": "Audit4_SW_KPL_Independence", "pass": True, "errors": [], "metrics": {}}
    pit = pd.read_parquet(PIT_5Y_PATH)
    latest_dt = str(pit["as_of_date"].max())
    cur = pit[pit["as_of_date"] == latest_dt].copy()

    # 4.1 Compare vs Shenwan 2021 PIT at latest_dt
    sw = pd.read_parquet(SW_PATH)
    sw21 = sw[sw["is_sw2021"] == True].copy()
    sw21["code6"] = sw21["code"].astype(str).str.zfill(6)
    sw21 = sw21[(sw21["start_date"] <= latest_dt) & (sw21["end_date"].isna() | (sw21["end_date"] >= latest_dt))]
    sw21 = sw21.sort_values("start_date").drop_duplicates("code6", keep="last")[["code6", "sw1", "sw2", "sw3"]]
    m = cur.merge(sw21, on="code6", how="left")

    # Expected naive SW1 homes for key emerging mainlines
    expected_sw1_map = {
        "ML_HUMANOID_ROBOT": {"机械设备"},
        "ML_OVERSEAS_AI_COMPUTE": {"通信"},
        "ML_DEEPSEEK_AI_APP": {"计算机"},
        "ML_DOMESTIC_AI_HUAWEI": {"计算机", "电子"},
        "ML_COMMERCIAL_SPACE": {"国防军工"},
        "ML_LOW_ALTITUDE_EVTOL": {"国防军工"},
        "ML_SOLID_LITHIUM_BATTERY": {"电力设备"},
    }
    sw_corrections = {}
    for l1, exp_sw in expected_sw1_map.items():
        sub = m[(m["l1_id"] == l1) & (m["core_tier"].str.startswith(("T1", "T2")))]
        sub_valid = sub.dropna(subset=["sw1"])
        n_tot = int(len(sub_valid))
        n_cross = int((~sub_valid["sw1"].isin(exp_sw)).sum())
        sw_dist = sub_valid["sw1"].value_counts().head(6).to_dict()
        sw_corrections[l1] = {
            "t1_t2_cnt": n_tot,
            "cross_sw1_cnt": n_cross,
            "cross_sw1_pct": round(n_cross / n_tot, 4) if n_tot else 0.0,
            "top_sw1_sources": sw_dist,
        }
    # Multi-mainline share (impossible in single-label SW)
    by_stock = cur.groupby("code6")["stock_ml_weight"].agg(["count", "max"])
    multi_cnt = int((by_stock["count"] >= 2).sum())
    balanced_dual = int(((by_stock["count"] >= 2) & (by_stock["max"] <= 0.75)).sum())
    res["metrics"]["latest_date"] = latest_dt
    res["metrics"]["active_stocks_in_pit"] = int(len(by_stock))
    res["metrics"]["multi_mainline_stocks"] = multi_cnt
    res["metrics"]["multi_mainline_pct"] = round(multi_cnt / max(len(by_stock), 1), 4)
    res["metrics"]["balanced_dual_stocks_maxw_le_075"] = balanced_dual
    res["metrics"]["sw_cross_industry_corrections"] = sw_corrections

    # 4.2 Compare vs Kaipanla (trailing 180d up to latest_dt)
    kpl_theme_patterns = {
        "ML_HUMANOID_ROBOT": re.compile(r"人形机器人|机器人|灵巧手|减速器|丝杠|具身"),
        "ML_OVERSEAS_AI_COMPUTE": re.compile(r"CPO|光模块|英伟达|铜缆|液冷|算力硬件|PCB"),
        "ML_DEEPSEEK_AI_APP": re.compile(r"DeepSeek|AI应用|AI智能体|大模型|算力租赁"),
        "ML_COMMERCIAL_SPACE": re.compile(r"商业航天|卫星互联网|低轨卫星|航天"),
        "ML_LOW_ALTITUDE_EVTOL": re.compile(r"低空经济|飞行汽车|eVTOL|无人机"),
    }
    kpl_days: dict[str, dict[str, int]] = {k: defaultdict(int) for k in kpl_theme_patterns}
    kpl_dates_seen = []
    with open(KPL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            dt = str(obj.get("date", ""))
            if "2026-03-01" <= dt <= latest_dt:
                kpl_dates_seen.append(dt)
                for pl in obj.get("plates", []):
                    pname = str(pl.get("plate", ""))
                    for l1, pat in kpl_theme_patterns.items():
                        if pat.search(pname):
                            for st in pl.get("stocks", []):
                                c6 = str(st[0]).strip().zfill(6)
                                if not is_bj_code(c6):
                                    kpl_days[l1][c6] += 1
    kpl_cmp = {}
    for l1 in kpl_theme_patterns:
        k_map = kpl_days[l1]
        k_all = set(k_map.keys())
        k_temp = {c for c, d in k_map.items() if d <= 3}
        our_l1 = cur[cur["l1_id"] == l1]
        our_all = set(our_l1["code6"])
        our_core = set(our_l1[our_l1["core_tier"].str.startswith(("T1", "T2"))]["code6"])
        k_rej = k_all - our_core
        k_temp_rej = k_temp - our_core
        our_core_not_in_kpl = our_core - k_all
        # Compare tape_score / up_win_ex of our T1 Top20 vs KPL-only rejected stocks (that still exist in cur)
        our_t20 = our_l1.nsmallest(20, "rank_in_l1")
        kpl_rej_in_l1 = our_l1[our_l1["code6"].isin(k_rej)]
        kpl_cmp[l1] = {
            "kpl_total_tagged_180d": len(k_all),
            "kpl_temp_le3d": len(k_temp),
            "our_core_t1_t2": len(our_core),
            "kpl_rejected_from_core": len(k_rej),
            "kpl_rejected_pct": round(len(k_rej) / max(len(k_all), 1), 4),
            "kpl_temp_rejected_pct": round(len(k_temp_rej) / max(len(k_temp), 1), 4),
            "our_core_missed_by_kpl": len(our_core_not_in_kpl),
            "our_top20_mean_tape_score": round(float(our_t20["tape_score"].mean()), 2) if len(our_t20) else None,
            "our_top20_mean_up_win_ex": round(float(our_t20["up_win_ex"].mean()), 4) if len(our_t20) else None,
            "kpl_rej_in_l1_mean_tape_score": round(float(kpl_rej_in_l1["tape_score"].mean()), 2) if len(kpl_rej_in_l1) else None,
            "kpl_rej_in_l1_mean_up_win_ex": round(float(kpl_rej_in_l1["up_win_ex"].mean()), 4) if len(kpl_rej_in_l1) else None,
        }
    res["metrics"]["kpl_window_days"] = len(set(kpl_dates_seen))
    res["metrics"]["kpl_comparison"] = kpl_cmp
    return res


def _summarize_series(vals: list[float], bench_vals: list[float] | None = None) -> dict[str, Any]:
    if not vals:
        return {"n": 0}
    arr = np.asarray(vals, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    pl_ratio = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else np.nan
    eq = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    max_dd = float(((eq / peak) - 1.0).min() * 100)
    out = {
        "n": int(len(arr)),
        "mean_pct": round(float(arr.mean() * 100), 3),
        "win_rate_pct": round(float((arr > 0).mean() * 100), 2),
        "pl_ratio": round(pl_ratio, 3) if not np.isnan(pl_ratio) else None,
        "cum_pct": round(float((eq[-1] - 1.0) * 100), 2),
        "max_dd_pct": round(max_dd, 2),
    }
    if bench_vals is not None and len(bench_vals) == len(vals):
        barr = np.asarray(bench_vals, dtype=float)
        ex = arr - barr
        out["bench_cum_pct"] = round(float((np.prod(1.0 + barr) - 1.0) * 100), 2)
        out["net_excess_cum_pct"] = round(out["cum_pct"] - out["bench_cum_pct"], 2)
        out["mean_ex_pct"] = round(float(ex.mean() * 100), 3)
        out["ex_win_rate_pct"] = round(float((ex > 0).mean() * 100), 2)
    return out


def audit_check5a_pit_backtest(mkt_df: pd.DataFrame, csi_map: dict[str, float]) -> dict[str, Any]:
    """Audit 5A: 5-year strict PIT backtest validation (D15 compliant)."""
    res: dict[str, Any] = {"name": "Audit5A_5Y_PIT_Backtest", "pass": True, "errors": [], "metrics": {}}
    pit = pd.read_parquet(PIT_5Y_PATH)
    regime = pd.read_parquet(REGIME_PATH) if REGIME_PATH.exists() else pd.DataFrame()
    as_of_dates = sorted(pit["as_of_date"].unique())

    # Pre-index daily data by date for fast slicing
    all_dates = sorted(mkt_df["date"].unique())
    mkt_ew = mkt_df.groupby("date")["ret_clean"].mean().to_dict()
    by_date = {d: g.set_index("code6") for d, g in mkt_df[mkt_df["date"] >= "2021-01-01"].groupby("date", sort=False)}
    # Also precompute last tradable adj_c per code6 within each month (handles delisted gracefully!)
    wave_monthly_spreads = []  # (month_end, top20_ret, low_ret, mkt_ret, csi_ret)
    exante_monthly = []        # (month_end, top20_ret, low_ret, mkt_ret, csi_ret)
    upday_daily_records = []   # (trade_date, top20_ex, low_ex, top20_ge5, low_ge5, top20_win, low_win)

    for idx in range(len(as_of_dates) - 1):
        t_m = as_of_dates[idx]
        t_next = as_of_dates[idx + 1]
        m_days = [d for d in all_dates if t_m < d <= t_next]
        if len(m_days) < 3:
            continue
        d_entry = m_days[0]
        snap = pit[pit["as_of_date"] == t_m]
        if snap.empty or d_entry not in by_date:
            continue
        df_entry = by_date[d_entry]
        # Compute monthly holding return from d_entry open -> last tradable close in m_days (delisted safe!)
        sub_m = mkt_df[(mkt_df["date"] >= d_entry) & (mkt_df["date"] <= t_next) & (~mkt_df["is_halt"])]
        last_close = sub_m.sort_values("date").groupby("code6")["adj_c"].last()
        buyable = df_entry[(~df_entry["is_halt"]) & (~df_entry["is_yizi"]) & (df_entry["adj_o"] > 0)]
        common = buyable.index.intersection(last_close.index)
        m_ret = (last_close.loc[common] / buyable.loc[common, "adj_o"] - 1.0).clip(-0.80, 3.0)
        mkt_m_ret = float(m_ret.mean())
        csi_m_ret = float(np.prod([1.0 + csi_map.get(d, 0.0) for d in m_days]) - 1.0)

        # Compute L1 equal-weight monthly return & daily excess returns for month m+1
        l1_top20_map, l1_low_map, l1_all_map, l1_m_rets = {}, {}, {}, {}
        for l1, g in snap.groupby("l1_id", sort=False):
            g_sorted = g.sort_values("rank_in_l1")
            codes_all = [c for c in g_sorted["code6"] if c in m_ret.index]
            if len(codes_all) < 15:
                continue
            top20 = [c for c in g_sorted.head(20)["code6"] if c in m_ret.index]
            med_rank = g_sorted["rank_in_l1"].median()
            low_grp = [c for c in g_sorted[g_sorted["rank_in_l1"] > med_rank]["code6"] if c in m_ret.index]
            if len(top20) >= 5 and len(low_grp) >= 5:
                l1_top20_map[l1] = top20
                l1_low_map[l1] = low_grp
                l1_all_map[l1] = codes_all
                l1_m_rets[l1] = float(m_ret.loc[codes_all].mean())
        if not l1_m_rets:
            continue
        # 1) Strong-wave L1s in month m+1 (top 5 L1s with excess >= +2%)
        strong_l1s = [
            l1 for l1, r in sorted(l1_m_rets.items(), key=lambda x: -x[1])[:5]
            if (r - mkt_m_ret) >= 0.02
        ]
        if strong_l1s:
            t20_r = float(np.mean([m_ret.loc[l1_top20_map[l1]].mean() for l1 in strong_l1s]))
            low_r = float(np.mean([m_ret.loc[l1_low_map[l1]].mean() for l1 in strong_l1s]))
            wave_monthly_spreads.append((t_next, t20_r, low_r, mkt_m_ret, csi_m_ret))

        # 2) Pure Ex-Ante PIT Top-3 active L1s from regime table at t_m
        if not regime.empty:
            reg_t = regime[(regime["as_of_date"] == t_m) & (regime["level"] == "L1")].sort_values("rank_in_market")
            ex_l1s = [l1 for l1 in reg_t["l1_id"].tolist() if l1 in l1_top20_map][:3]
            if ex_l1s:
                t20_e = float(np.mean([m_ret.loc[l1_top20_map[l1]].mean() for l1 in ex_l1s]))
                low_e = float(np.mean([m_ret.loc[l1_low_map[l1]].mean() for l1 in ex_l1s]))
                exante_monthly.append((t_next, t20_e, low_e, mkt_m_ret, csi_m_ret))

        # 3) Out-of-sample Big-Up-Day Follow-Through + 3-Regime Market Strength Breakdown
        day_buf = defaultdict(list)
        if "arch_buf" not in locals():
            arch_buf = {rg: defaultdict(list) for rg in ("weak_lt_m05", "choppy_m05_p08", "strong_gt_p08")}
            arch_groups = {
                "defensive_cons_bank": {"ML_CONSUMER_NEW_RETAIL", "ML_BANK_HIGH_DIVIDEND", "ML_APPLIANCE_HOME_TEXTILE", "ML_COAL_OIL_GAS"},
                "humanoid_robotics": {"ML_HUMANOID_ROBOT"},
                "ai_compute_semi": {"ML_OVERSEAS_AI_COMPUTE", "ML_DOMESTIC_AI_HUAWEI", "ML_SEMI_EQUIP_MAT_PACK", "ML_DEEPSEEK_AI_APP", "ML_MEMORY_DOMESTIC_IC"},
                "gold_metals": {"ML_GOLD_PRECIOUS", "ML_COPPER_ALUMINUM", "ML_RAREEARTH_MINOR_METAL"},
            }
        for d in m_days:
            if d not in by_date:
                continue
            dfd = by_date[d]
            trad = dfd[(~dfd["is_halt"]) & (~dfd["is_yizi"])]
            ew_d = mkt_ew.get(d, 0.0)
            rg = "weak_lt_m05" if ew_d < -0.005 else ("strong_gt_p08" if ew_d > 0.008 else "choppy_m05_p08")
            # Daily archetype excess across ALL trading days (strictly T-1 PIT Top-20)
            for aname, al1s in arch_groups.items():
                vals_a = []
                for al1 in al1s:
                    if al1 in l1_top20_map:
                        sa = trad.loc[trad.index.intersection(l1_top20_map[al1]), "ret_clean"]
                        if len(sa) >= 5:
                            vals_a.append(float(sa.mean() - ew_d))
                if vals_a:
                    arch_buf[rg][aname].append(float(np.mean(vals_a)))
            for l1, t20 in l1_top20_map.items():
                low = l1_low_map[l1]
                all_c = l1_all_map[l1]
                sub_all = trad.loc[trad.index.intersection(all_c), "ret_clean"]
                if len(sub_all) < 10:
                    continue
                l1_ex_d = float(sub_all.mean() - ew_d)
                if l1_ex_d >= 0.015:
                    s_t20 = trad.loc[trad.index.intersection(t20), "ret_clean"]
                    s_low = trad.loc[trad.index.intersection(low), "ret_clean"]
                    if len(s_t20) >= 5 and len(s_low) >= 5:
                        day_buf[d].append((
                            float(s_t20.mean() - ew_d), float(s_low.mean() - ew_d),
                            float((s_t20 >= 0.05).mean()), float((s_low >= 0.05).mean()),
                            float((s_t20 > ew_d).mean()), float((s_low > ew_d).mean()),
                        ))
        for d, rows in day_buf.items():
            arr = np.mean(rows, axis=0)
            ew_d = mkt_ew.get(d, 0.0)
            rg = "weak_lt_m05" if ew_d < -0.005 else ("strong_gt_p08" if ew_d > 0.008 else "choppy_m05_p08")
            upday_daily_records.append((d, *arr.tolist(), rg))

    def _split_periods(recs, date_idx=0):
        return {
            "full_5y_2021_2026": recs,
            "recent_3y_2024_2026": [r for r in recs if r[date_idx] >= "2024-01-01"],
            "recent_1y_202512_202612": [r for r in recs if r[date_idx] >= "2025-12-01"],
        }

    res["metrics"]["strong_wave_monthly_t20_vs_low"] = {}
    for p_name, recs in _split_periods(wave_monthly_spreads).items():
        res["metrics"]["strong_wave_monthly_t20_vs_low"][p_name] = {
            "top20_vs_csi300": _summarize_series([r[1] for r in recs], [r[4] for r in recs]),
            "top20_vs_low_spread": _summarize_series([r[1] - r[2] for r in recs]),
            "low_vs_csi300": _summarize_series([r[2] for r in recs], [r[4] for r in recs]),
            "top20_vs_all_a_ew": _summarize_series([r[1] for r in recs], [r[3] for r in recs]),
        }
    res["metrics"]["exante_pit_top3_l1_rotation"] = {}
    for p_name, recs in _split_periods(exante_monthly).items():
        res["metrics"]["exante_pit_top3_l1_rotation"][p_name] = {
            "top20_vs_csi300": _summarize_series([r[1] for r in recs], [r[4] for r in recs]),
            "top20_vs_all_a_ew": _summarize_series([r[1] for r in recs], [r[3] for r in recs]),
            "top20_vs_low_spread": _summarize_series([r[1] - r[2] for r in recs]),
        }
    res["metrics"]["oos_big_upday_follow_date_ew"] = {}
    for p_name, recs in _split_periods(upday_daily_records).items():
        if recs:
            res["metrics"]["oos_big_upday_follow_date_ew"][p_name] = {
                "n_dates": len(recs),
                "top20_mean_ex_pct": round(float(np.mean([r[1] for r in recs]) * 100), 3),
                "low_mean_ex_pct": round(float(np.mean([r[2] for r in recs]) * 100), 3),
                "spread_ex_pct": round(float(np.mean([r[1] - r[2] for r in recs]) * 100), 3),
                "spread_win_rate_pct": round(float(np.mean([r[1] > r[2] for r in recs]) * 100), 2),
                "top20_ge5_pct": round(float(np.mean([r[3] for r in recs]) * 100), 2),
                "low_ge5_pct": round(float(np.mean([r[4] for r in recs]) * 100), 2),
                "top20_win_ew_pct": round(float(np.mean([r[5] for r in recs]) * 100), 2),
                "low_win_ew_pct": round(float(np.mean([r[6] for r in recs]) * 100), 2),
            }
    # 3-Regime Market Strength Breakdown (Buwen 11:11)
    res["metrics"]["oos_big_upday_by_mkt_regime"] = {}
    for rg in ("weak_lt_m05", "choppy_m05_p08", "strong_gt_p08"):
        rsub = [r for r in upday_daily_records if r[7] == rg]
        if rsub:
            res["metrics"]["oos_big_upday_by_mkt_regime"][rg] = {
                "n_dates": len(rsub),
                "top20_mean_ex_pct": round(float(np.mean([r[1] for r in rsub]) * 100), 3),
                "low_mean_ex_pct": round(float(np.mean([r[2] for r in rsub]) * 100), 3),
                "spread_ex_pct": round(float(np.mean([r[1] - r[2] for r in rsub]) * 100), 3),
                "spread_win_rate_pct": round(float(np.mean([r[1] > r[2] for r in rsub]) * 100), 2),
                "top20_ge5_pct": round(float(np.mean([r[3] for r in rsub]) * 100), 2),
            }
    res["metrics"]["archetype_daily_ex_by_mkt_regime"] = {
        rg: {
            an: {
                "n_dates": len(vs),
                "mean_ex_pct": round(float(np.mean(vs) * 100), 3),
                "win_ew_pct": round(float(np.mean([v > 0 for v in vs]) * 100), 2),
            }
            for an, vs in adict.items() if vs
        }
        for rg, adict in arch_buf.items()
    }
    # Pass criteria: Full 5Y OOS big-up-day spread > 0 and strong-wave monthly spread > 0
    full_up = res["metrics"]["oos_big_upday_follow_date_ew"].get("full_5y_2021_2026", {})
    full_wv = res["metrics"]["strong_wave_monthly_t20_vs_low"].get("full_5y_2021_2026", {}).get("top20_vs_low_spread", {})
    if full_up.get("spread_ex_pct", -1) <= 0:
        res["pass"] = False
        res["errors"].append(f"OOS big-up-day Top20 vs Low spread <= 0: {full_up.get('spread_ex_pct')}")
    if full_wv.get("mean_pct", -1) <= 0:
        res["pass"] = False
        res["errors"].append(f"Strong-wave monthly Top20 vs Low spread <= 0: {full_wv.get('mean_pct')}")
    return res


def _compile_taxonomy_level(level_name: str) -> list[dict[str, Any]]:
    """Build unified track keyword entries for L1 (32), L2 (82), or L3 (154)."""
    tax_v1 = json.loads(TAX_V1.read_text())
    entries = []
    if level_name == "L1_32":
        for m in tax_v1["mainlines"]:
            st = list(m.get("strict_keywords", []))
            ct = list(m.get("context_keywords", []))
            ex = list(m.get("exclude_keywords", []))
            for s in m.get("subsectors", []):
                st.extend(s.get("strict_keywords", []))
                ct.extend(s.get("context_keywords", []))
            entries.append({"id": m["l1_id"], "name": m["l1_name"],
                            "strict_raw": list(dict.fromkeys(st)), "ctx_raw": list(dict.fromkeys(ct)),
                            "excl_raw": list(dict.fromkeys(ex))})
    elif level_name == "L2_82":
        for m in tax_v1["mainlines"]:
            for s in m.get("subsectors", []):
                entries.append({"id": s["l2_id"], "name": s["l2_name"],
                                "strict_raw": list(dict.fromkeys(s.get("strict_keywords", []))),
                                "ctx_raw": list(dict.fromkeys(s.get("context_keywords", []))),
                                "excl_raw": list(dict.fromkeys(s.get("exclude_keywords", [])))})
    elif level_name == "L3_154":
        tax_l3 = json.loads(TAX_L3.read_text())
        for t in tax_l3["l3_tracks"]:
            entries.append({"id": t["l3_id"], "name": t["l3_name"],
                            "strict_raw": list(dict.fromkeys(t.get("strict_keywords", []))),
                            "ctx_raw": list(dict.fromkeys(t.get("context_keywords", []))),
                            "excl_raw": list(dict.fromkeys(t.get("exclude_keywords", [])))})
    return entries


def _match_texts_blocked(unique_texts: list[str], entries: list[dict[str, Any]], block_sz: int = 16) -> dict[str, list[tuple[int, float]]]:
    """O(len(text)) exact bigram-indexed matcher for 32/82/154 tracks (~3-5s total)."""
    bigram_map: dict[str, list[tuple[int, float, str, re.Pattern[str] | None]]] = defaultdict(list)
    raw_rules: list[tuple[int, float, re.Pattern[str]]] = []
    excl_pats: list[re.Pattern[str] | None] = []
    ascii_re = re.compile(r"^[A-Za-z0-9\-\+\./\s]+$")

    for i, e in enumerate(entries):
        ex_list = [compile_kw_pattern(k) for k in e["excl_raw"]]
        excl_pats.append(re.compile("|".join(f"(?:{p.pattern})" for p in ex_list), re.IGNORECASE) if ex_list else None)
        for wt, kws in ((1.0, e["strict_raw"]), (0.35, e["ctx_raw"])):
            for kw in kws:
                if kw.startswith("RAW:"):
                    raw_rules.append((i, wt, re.compile(kw[4:], re.IGNORECASE)))
                elif len(kw) >= 2:
                    kl = kw.lower()
                    pat = compile_kw_pattern(kw) if ascii_re.match(kw) else None
                    bigram_map[kl[:2]].append((i, wt, kl, pat))

    out: dict[str, list[tuple[int, float]]] = {}
    for txt in unique_texts:
        if not txt:
            continue
        low = txt.lower()
        scores: dict[int, float] = {}
        n = len(low)
        for pos in range(n - 1):
            cands = bigram_map.get(low[pos:pos + 2])
            if not cands:
                continue
            for idx, wt, kl, pat in cands:
                if scores.get(idx, 0.0) >= wt:
                    continue
                if pat is None:
                    if low.startswith(kl, pos):
                        scores[idx] = wt
                else:
                    if low.startswith(kl, pos) and pat.search(txt):
                        scores[idx] = wt
        for idx, wt, pat in raw_rules:
            if scores.get(idx, 0.0) < wt and pat.search(txt):
                scores[idx] = wt
        if scores:
            hits = []
            for idx, wt in scores.items():
                ep = excl_pats[idx]
                if ep is not None and ep.search(txt):
                    continue
                hits.append((idx, wt))
            if hits:
                out[txt] = hits
    return out


def _load_pit_text_events() -> pd.DataFrame:
    """Load unified strict-PIT text events (mainop/concept + broker titles + zsxq >= 2025-02)."""
    rows = []
    # 1. a_concept_business_pit
    cb = pd.read_parquet(
        DATA_DIR / "a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "code", "item_name"],
    )
    cb["code6"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[~cb["code6"].str.startswith(("8", "4", "92"))].copy()
    cb["avail_date"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
    cb["src"] = np.where(cb["record_type"] == "MAINOP_PRODUCT_PIT", "mainop", "ir_concept")
    cb["text"] = cb["item_name"].fillna("").astype(str).str.strip()
    rows.append(cb[["avail_date", "code6", "src", "text"]])
    # 2. a_broker_reports_5y_pit
    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "title"],
    )
    br["code6"] = br["code"].astype(str).str.zfill(6)
    br = br[~br["code6"].str.startswith(("8", "4", "92"))].copy()
    br["avail_date"] = br["publish_date"].astype(str).str.slice(0, 10)
    br["src"] = "broker"
    br["text"] = br["title"].fillna("").astype(str).str.strip()
    rows.append(br[["avail_date", "code6", "src", "text"]])
    # 3. zsxq_unified_ssot_pit (>= 2025-02, excl ad/recap)
    zs = pd.read_parquet(
        DATA_DIR / "zsxq_unified_ssot_pit.parquet",
        columns=["eod_trade_date", "date", "is_empty_or_ad", "is_recap", "pit_listed_tickers", "full_clean_text"],
    )
    zs = zs[(~zs["is_empty_or_ad"]) & (~zs["is_recap"]) & (zs["pit_listed_tickers"].fillna("") != "")].copy()
    zs["avail_date"] = zs["eod_trade_date"].fillna(zs["date"]).astype(str).str.slice(0, 10)
    zs["text"] = zs["full_clean_text"].fillna("").astype(str).str.slice(0, 320)
    zs_recs = []
    for adt, tks, txt in zip(zs["avail_date"], zs["pit_listed_tickers"], zs["text"]):
        for tk in str(tks).split(","):
            c6 = tk.strip()[:6]
            if len(c6) == 6 and c6.isdigit() and not is_bj_code(c6):
                zs_recs.append((adt, c6, "zsxq", txt))
    if zs_recs:
        rows.append(pd.DataFrame(zs_recs, columns=["avail_date", "code6", "src", "text"]))
    ev = pd.concat(rows, ignore_index=True)
    ev = ev[ev["text"].str.len() >= 2].copy()
    return ev


def audit_check5b_granularity_tournament(mkt_df: pd.DataFrame, csi_map: dict[str, float]) -> dict[str, Any]:
    """Audit 5B: Apples-to-apples 5Y strict PIT tournament: 32 L1 vs 82 L2 vs 154 L3."""
    res: dict[str, Any] = {"name": "Audit5B_Granularity_32_82_154", "pass": True, "errors": [], "levels": {}}
    ev = _load_pit_text_events()
    unique_texts = ev["text"].unique().tolist()

    # Build dense daily excess return matrix (T x N_stocks) for ultra-fast vectorized PIT calc
    sub_mkt = mkt_df[mkt_df["date"] >= "2020-07-01"].copy()
    all_dates = sorted(sub_mkt["date"].unique())
    d2i = {d: i for i, d in enumerate(all_dates)}
    by_m = {d[:7]: d for d in all_dates if d >= "2021-01-01"}
    as_of_dates = [by_m[m] for m in sorted(by_m)]
    codes = sorted(sub_mkt["code6"].unique())
    c2i = {c: i for i, c in enumerate(codes)}
    n_t, n_s = len(all_dates), len(codes)

    ret_mat = np.full((n_t, n_s), np.nan, dtype=np.float32)
    buyable_mat = np.zeros((n_t, n_s), dtype=bool)
    adj_o_mat = np.full((n_t, n_s), np.nan, dtype=np.float32)
    adj_c_mat = np.full((n_t, n_s), np.nan, dtype=np.float32)
    di = sub_mkt["date"].map(d2i).to_numpy()
    ci = sub_mkt["code6"].map(c2i).to_numpy()
    ret_mat[di, ci] = sub_mkt["ret_clean"].to_numpy(dtype=np.float32)
    buyable_mat[di, ci] = ((~sub_mkt["is_halt"]) & (~sub_mkt["is_yizi"]) & (sub_mkt["adj_o"] > 0)).to_numpy()
    adj_o_mat[di, ci] = sub_mkt["adj_o"].to_numpy(dtype=np.float32)
    adj_c_mat[di, ci] = sub_mkt["adj_c"].to_numpy(dtype=np.float32)
    mkt_ew_vec = np.nanmean(ret_mat, axis=1)
    ex_mat = ret_mat - mkt_ew_vec[:, None]

    # Map text events to integer indices & days
    ev = ev[ev["code6"].isin(c2i)].copy()
    ev["ci"] = ev["code6"].map(c2i).to_numpy(dtype=np.int32)
    ev["day_ord"] = pd.to_datetime(ev["avail_date"]).map(pd.Timestamp.toordinal).to_numpy(dtype=np.int32)
    ev["is_mainop"] = (ev["src"] == "mainop").to_numpy()
    ev_texts = ev["text"].tolist()

    for level_name in ("L1_32", "L2_82", "L3_154"):
        t0 = time.time()
        entries = _compile_taxonomy_level(level_name)
        n_tr = len(entries)
        tmap = _match_texts_blocked(unique_texts, entries)
        # Explode matched events into compact numpy arrays
        h_ci, h_tr, h_day, h_wt, h_mo = [], [], [], [], []
        for c_idx, d_ord, is_mo, txt in zip(ev["ci"], ev["day_ord"], ev["is_mainop"], ev_texts):
            hits = tmap.get(txt)
            if hits:
                for tr_idx, w in hits:
                    h_ci.append(c_idx); h_tr.append(tr_idx); h_day.append(d_ord)
                    h_wt.append(w); h_mo.append(is_mo)
        h_ci = np.asarray(h_ci, dtype=np.int32)
        h_tr = np.asarray(h_tr, dtype=np.int32)
        h_day = np.asarray(h_day, dtype=np.int32)
        h_wt = np.asarray(h_wt, dtype=np.float32)
        h_mo = np.asarray(h_mo, dtype=bool)
        order = np.argsort(h_day)
        h_ci, h_tr, h_day, h_wt, h_mo = h_ci[order], h_tr[order], h_day[order], h_wt[order], h_mo[order]

        # Strict PIT monthly loop
        sparse_lt5, sparse_lt15, tr_counts, purity_corrs = [], [], [], []
        upday_top15_ex, upday_rest_ex, upday_ge5 = [], [], []
        upday_by_rg = {rg: [] for rg in ("weak_lt_m05", "choppy_m05_p08", "strong_gt_p08")}
        mom_top3_m_rets, persist_corrs = [], []

        for m_idx in range(len(as_of_dates) - 1):
            t_m = as_of_dates[m_idx]
            t_next = as_of_dates[m_idx + 1]
            ti_m = d2i[t_m]
            ti_next = d2i[t_next]
            if ti_m < 120 or ti_next <= ti_m + 2:
                continue
            ord_m = pd.Timestamp(t_m).toordinal()
            end_pos = int(np.searchsorted(h_day, ord_m, side="right"))
            # Slice strictly <= ord_m
            d_sub = h_day[:end_pos]
            age = ord_m - d_sub
            # mainop persists 730d, news/broker/zsxq decays over 365d
            keep = (h_mo[:end_pos] & (age <= 730)) | ((~h_mo[:end_pos]) & (age <= 365))
            if not np.any(keep):
                continue
            w_eff = h_wt[:end_pos][keep] * np.where(h_mo[:end_pos][keep], 1.2, np.exp(-age[keep] / 120.0))
            fund_mat = np.zeros((n_s, n_tr), dtype=np.float32)
            np.add.at(fund_mat, (h_ci[:end_pos][keep], h_tr[:end_pos][keep]), w_eff)
            # Filter to stocks active at t_m (had non-nan return in last 10 trading days <= ti_m)
            active_s = np.any(~np.isnan(ret_mat[ti_m - 9:ti_m + 1]), axis=0)
            fund_mat[~active_s] = 0.0
            # Trailing 120d window <= ti_m
            ex_win = ex_mat[ti_m - 119:ti_m + 1]  # (120, n_s)
            ex_60 = ex_mat[ti_m - 59:ti_m + 1]
            # Evaluate tracks
            track_ex_hist = np.full((120, n_tr), np.nan, dtype=np.float32)
            track_top15_idx: dict[int, np.ndarray] = {}
            track_all_idx: dict[int, np.ndarray] = {}
            track_mom_1m: dict[int, float] = {}
            n_lt5, n_lt15 = 0, 0
            for k in range(n_tr):
                f_col = fund_mat[:, k]
                cand = np.flatnonzero(f_col > 0.25)
                tr_counts.append(int(len(cand)))
                if len(cand) < 5:
                    n_lt5 += 1
                    n_lt15 += 1
                    continue
                if len(cand) < 15:
                    n_lt15 += 1
                # Anchor basket: top 15 by strict PIT fund score
                anc = cand[np.argsort(-f_col[cand])[:15]]
                tr_curve = np.nanmean(ex_win[:, anc], axis=1)
                if np.sum(~np.isnan(tr_curve)) < 40:
                    continue
                track_ex_hist[:, k] = tr_curve
                # Score candidates = 50% fund rank + 50% trailing 60d corr with LOO track curve
                tr_c60 = tr_curve[-60:]
                sub_ex60 = ex_60[:, cand]
                # Fast correlation of cand stocks vs tr_c60
                tc_z = tr_c60 - np.nanmean(tr_c60)
                tc_std = np.sqrt(np.nansum(tc_z ** 2)) + 1e-8
                sx_mean = np.nanmean(sub_ex60, axis=0)
                sx_z = np.where(np.isnan(sub_ex60), 0.0, sub_ex60 - sx_mean[None, :])
                sx_std = np.sqrt(np.sum(sx_z ** 2, axis=0)) + 1e-8
                corrs = (np.where(np.isnan(tc_z), 0.0, tc_z) @ sx_z) / (tc_std * sx_std)
                # Combine normalized fund + corr
                f_norm = np.log1p(f_col[cand])
                f_norm = f_norm / (f_norm.max() + 1e-8)
                combo = 0.5 * f_norm + 0.5 * np.clip(corrs, -0.5, 1.0)
                ord_c = np.argsort(-combo)
                top15 = cand[ord_c[:15]]
                track_top15_idx[k] = top15
                track_all_idx[k] = cand
                purity_corrs.append(float(np.nanmean(corrs[ord_c[:min(15, len(ord_c))]])))
                # Strict PIT trailing 1M (20d) excess momentum
                track_mom_1m[k] = float(np.nansum(tr_curve[-20:]))
            sparse_lt5.append(n_lt5 / n_tr)
            sparse_lt15.append(n_lt15 / n_tr)

            # Out-of-sample month m+1 evaluation (ti_m+1 .. ti_next)
            d_ent = ti_m + 1
            m_slice_c = adj_c_mat[d_ent:ti_next + 1]
            # Last valid close in month m+1 (delisted safe)
            valid_c = ~np.isnan(m_slice_c)
            has_any_c = np.any(valid_c, axis=0)
            last_pos = m_slice_c.shape[0] - 1 - np.argmax(valid_c[::-1], axis=0)
            last_c = np.where(has_any_c, m_slice_c[last_pos, np.arange(n_s)], np.nan)
            open_ent = np.where(buyable_mat[d_ent], adj_o_mat[d_ent], np.nan)
            m_ret_vec = np.clip(last_c / open_ent - 1.0, -0.80, 3.0)
            ew_m = float(np.nanmean(m_ret_vec))
            csi_m = float(np.prod([1.0 + csi_map.get(all_dates[j], 0.0) for j in range(d_ent, ti_next + 1)]) - 1.0)

            # A) Persistence & Ex-Ante Top-3 Momentum Tracks -> buy Top-15
            moms, futs = [], []
            fut_map = {}
            for k, t15 in track_top15_idx.items():
                r_all = m_ret_vec[track_all_idx[k]]
                r_all = r_all[~np.isnan(r_all)]
                r_15 = m_ret_vec[t15]
                r_15 = r_15[~np.isnan(r_15)]
                if len(r_15) >= 3 and len(r_all) >= 5:
                    moms.append(track_mom_1m[k])
                    futs.append(float(r_all.mean() - ew_m))
                    fut_map[k] = float(r_15.mean())
            if len(moms) >= 8 and np.std(moms) > 1e-8 and np.std(futs) > 1e-8:
                persist_corrs.append(float(np.corrcoef(moms, futs)[0, 1]))
            top3_k = [k for k, _ in sorted(track_mom_1m.items(), key=lambda x: -x[1]) if k in fut_map][:3]
            if top3_k:
                mom_top3_m_rets.append((t_next, float(np.mean([fut_map[k] for k in top3_k])), csi_m, ew_m))

            # B) Out-of-sample Big-Up-Day Top-15 leader excess (date equal-weighted!)
            for d_j in range(d_ent, ti_next + 1):
                day_t15, day_rst, day_g5 = [], [], []
                ex_d = ex_mat[d_j]
                ret_d = ret_mat[d_j]
                b_d = buyable_mat[d_j]
                for k, t15 in track_top15_idx.items():
                    all_k = track_all_idx[k]
                    ok_all = all_k[b_d[all_k] & (~np.isnan(ex_d[all_k]))]
                    if len(ok_all) < 5:
                        continue
                    if float(np.mean(ex_d[ok_all])) >= 0.015:
                        ok_15 = t15[b_d[t15] & (~np.isnan(ex_d[t15]))]
                        if len(ok_15) >= 3:
                            day_t15.append(float(np.mean(ex_d[ok_15])))
                            day_g5.append(float(np.mean(ret_d[ok_15] >= 0.05)))
                            t15_set = set(t15.tolist())
                            rest = np.array([x for x in ok_all if x not in t15_set], dtype=np.int32)
                            if len(rest) >= 3:
                                day_rst.append(float(np.mean(ex_d[rest])))
                if day_t15:
                    m15 = float(np.mean(day_t15))
                    mg5 = float(np.mean(day_g5))
                    mrst = float(np.mean(day_rst)) if day_rst else np.nan
                    upday_top15_ex.append(m15)
                    upday_ge5.append(mg5)
                    if day_rst:
                        upday_rest_ex.append(mrst)
                    ew_j = float(mkt_ew_vec[d_j])
                    rg_j = "weak_lt_m05" if ew_j < -0.005 else ("strong_gt_p08" if ew_j > 0.008 else "choppy_m05_p08")
                    upday_by_rg[rg_j].append((m15, mrst, mg5))

        res["levels"][level_name] = {
            "n_tracks": n_tr,
            "runtime_sec": round(time.time() - t0, 1),
            "sparse_lt5_rate_pct": round(float(np.mean(sparse_lt5) * 100), 2),
            "sparse_lt15_rate_pct": round(float(np.mean(sparse_lt15) * 100), 2),
            "median_stocks_per_track": int(np.median(tr_counts)) if tr_counts else 0,
            "p25_stocks_per_track": int(np.percentile(tr_counts, 25)) if tr_counts else 0,
            "signal_purity_top15_corr": round(float(np.mean(purity_corrs)), 4) if purity_corrs else None,
            "oos_upday_dates": len(upday_top15_ex),
            "oos_upday_top15_ex_pct": round(float(np.mean(upday_top15_ex) * 100), 3) if upday_top15_ex else None,
            "oos_upday_rest_ex_pct": round(float(np.mean(upday_rest_ex) * 100), 3) if upday_rest_ex else None,
            "oos_upday_top15_ge5_pct": round(float(np.mean(upday_ge5) * 100), 2) if upday_ge5 else None,
            "oos_upday_by_mkt_regime": {
                rg: {
                    "n_dates": len(rows),
                    "top15_ex_pct": round(float(np.mean([x[0] for x in rows]) * 100), 3),
                    "rest_ex_pct": round(float(np.nanmean([x[1] for x in rows]) * 100), 3),
                    "spread_ex_pct": round(float(np.nanmean([x[0] - x[1] for x in rows]) * 100), 3),
                    "top15_ge5_pct": round(float(np.mean([x[2] for x in rows]) * 100), 2),
                }
                for rg, rows in upday_by_rg.items() if rows
            },
            "next_month_rank_persist_corr": round(float(np.mean(persist_corrs)), 4) if persist_corrs else None,
            "exante_top3_mom_5y_vs_csi300": _summarize_series(
                [r[1] for r in mom_top3_m_rets], [r[2] for r in mom_top3_m_rets]
            ),
            "exante_top3_mom_5y_vs_ew": _summarize_series(
                [r[1] for r in mom_top3_m_rets], [r[3] for r in mom_top3_m_rets]
            ),
            "exante_top3_mom_3y_vs_csi300": _summarize_series(
                [r[1] for r in mom_top3_m_rets if r[0] >= "2024-01-01"],
                [r[2] for r in mom_top3_m_rets if r[0] >= "2024-01-01"],
            ),
            "exante_top3_mom_1y_vs_csi300": _summarize_series(
                [r[1] for r in mom_top3_m_rets if r[0] >= "2025-12-01"],
                [r[2] for r in mom_top3_m_rets if r[0] >= "2025-12-01"],
            ),
        }
    return res


def _compare_section(full_path: Path, trunc_path: Path, date_str: str, key_cols: list[str], num_cols: list[str], cat_cols: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"file": full_path.name, "pass": True, "errors": []}
    if not full_path.exists() or not trunc_path.exists():
        out["pass"] = False
        out["errors"].append(f"Missing file: full={full_path.exists()} trunc={trunc_path.exists()}")
        return out
    df_f = pd.read_parquet(full_path)
    df_t = pd.read_parquet(trunc_path)
    sf = df_f[df_f["as_of_date"] == date_str].sort_values(key_cols).reset_index(drop=True)
    st = df_t[df_t["as_of_date"] == date_str].sort_values(key_cols).reset_index(drop=True)
    out["full_rows"] = int(len(sf))
    out["trunc_rows"] = int(len(st))
    if len(sf) != len(st) or len(sf) == 0:
        out["pass"] = False
        out["errors"].append(f"Row count mismatch at {date_str}: full={len(sf)} vs trunc={len(st)}")
        return out
    for kc in key_cols:
        mism = int((sf[kc].astype(str) != st[kc].astype(str)).sum())
        if mism > 0:
            out["pass"] = False
            out["errors"].append(f"Key mismatch on {kc}: {mism}")
    for cc in cat_cols:
        if cc in sf.columns and cc in st.columns:
            mism = int((sf[cc].fillna("").astype(str) != st[cc].fillna("").astype(str)).sum())
            if mism > 0:
                out["pass"] = False
                out["errors"].append(f"Categorical drift on {cc}: {mism}")
    max_drifts = {}
    for nc in num_cols:
        if nc in sf.columns and nc in st.columns:
            vf = sf[nc].to_numpy(dtype=np.float64)
            vt = st[nc].to_numpy(dtype=np.float64)
            both_nan = np.isnan(vf) & np.isnan(vt)
            one_nan = np.isnan(vf) ^ np.isnan(vt)
            if np.any(one_nan):
                out["pass"] = False
                out["errors"].append(f"NaN drift on {nc}: {int(one_nan.sum())} rows")
                max_drifts[nc] = float("inf")
            else:
                diff = np.abs(np.where(both_nan, 0.0, vf - vt))
                md = float(diff.max()) if len(diff) else 0.0
                max_drifts[nc] = md
                if md > 0.0:
                    out["pass"] = False
                    out["errors"].append(f"Numeric drift on {nc}: max_abs_diff={md:.8g}")
    out["max_abs_drift"] = max_drifts
    return out


def audit_check1_truncation_zero_drift(trunc_date: str = "2024-12-31", keep_sandbox: bool = False) -> dict[str, Any]:
    """Audit 1: Physical truncation --truncate-date 2024-12-31 zero-drift test across ALL PIT tables."""
    res: dict[str, Any] = {"name": "Audit1_Truncation_Zero_Drift", "trunc_date": trunc_date, "pass": True, "errors": [], "tables": []}
    sbox = Path(tempfile.mkdtemp(prefix=f"pit_audit_trunc_{trunc_date.replace('-','')}_"))
    shutil.copy2(TAX_V1, sbox / TAX_V1.name)
    try:
        steps = [
            ("pillar1", WORK_DIR / "build_pillar1_fund_pit.py", ["--truncate-date", trunc_date, "--out-dir", str(sbox)]),
            ("pillar2", WORK_DIR / "build_pillar2_sell_pit.py", ["--truncate-date", trunc_date, "--out-dir", str(sbox)]),
            ("pillar3", WORK_DIR / "build_pillar3_hot_pit.py", ["--truncate-date", trunc_date, "--out-dir", str(sbox)]),
            ("pillar4", WORK_DIR / "build_pillar4_tape_pit.py", ["--truncate-date", trunc_date, "--out-dir", str(sbox)]),
            ("crosscorr3d", WORK_DIR / "build_3d_crosscorr_tensor.py", ["--truncate-date", trunc_date, "--out-dir", str(sbox)]),
            ("fusion", WORK_DIR / "build_all_a_mainline_master.py", ["--truncate-date", trunc_date, "--out-dir", str(sbox)]),
        ]
        res["step_times"] = {}
        for tag, script, base_args in steps:
            if not script.exists():
                res["pass"] = False
                res["errors"].append(f"Missing script: {script.name}")
                return res
            # Detect optional input path overrides from --help so sandbox chains sandbox outputs!
            hp = subprocess.run([PYTHON_BIN, str(script), "--help"], capture_output=True, text=True, timeout=20).stdout
            args = list(base_args)
            if "--taxonomy" in hp:
                args.extend(["--taxonomy", str(TAX_V1)])
            if tag == "fusion" and "--overrides" in hp:
                args.extend(["--overrides", str(OVERRIDES_PATH)])
            if tag == "pillar4":
                for flag, fname in [("--p1", "evidence_pillar1_pit.parquet"), ("--p2", "evidence_pillar2_pit.parquet"),
                                    ("--p3", "evidence_pillar3_pit.parquet"), ("--debunk", "debunk_flags_pit.parquet"),
                                    ("--out-regime", "mainline_wave_regime_pit.parquet")]:
                    if flag in hp:
                        args.extend([flag, str(sbox / fname)])
            elif tag == "crosscorr3d":
                for flag, fname in [("--in-dir", ""), ("--work-dir", ""), ("--track-exret", "track_daily_exret_pit.parquet"),
                                    ("--track-anchors", "track_anchor_baskets_pit.parquet"), ("--anchor-baskets", "track_anchor_baskets_pit.parquet"),
                                    ("--p1", "evidence_pillar1_pit.parquet"), ("--p2", "evidence_pillar2_pit.parquet")]:
                    if flag in hp:
                        args.extend([flag, str(sbox / fname) if fname else str(sbox)])
            elif tag == "fusion":
                if "--mode" in hp:
                    args.extend(["--mode", "pit-only"])
                for flag, fname in [("--in-dir", ""), ("--work-dir", ""), ("--corr-dir", ""),
                                    ("--p1", "evidence_pillar1_pit.parquet"), ("--p2", "evidence_pillar2_pit.parquet"),
                                    ("--p3", "evidence_pillar3_pit.parquet"), ("--p4", "evidence_pillar4_tape_pit.parquet"),
                                    ("--debunk", "debunk_flags_pit.parquet"), ("--corr3d", "stock_track_3d_corr_pit.parquet")]:
                    if flag in hp:
                        args.extend([flag, str(sbox / fname) if fname else str(sbox)])
            t0 = time.time()
            cp = subprocess.run([PYTHON_BIN, str(script), *args], capture_output=True, text=True, timeout=900)
            res["step_times"][tag] = round(time.time() - t0, 1)
            if cp.returncode != 0:
                res["pass"] = False
                res["errors"].append(f"{tag} failed (rc={cp.returncode}): {cp.stderr[-400:]}")
                return res
        # Compare 2024-12-31 cross-section across all key PIT tables
        checks = [
            (PIT_5Y_PATH, sbox / "all_a_mainline_pit_5y.parquet", ["code6", "l1_id", "l2_id"],
             ["chain_score", "tape_score", "total_score", "debunk_penalty", "rank_in_l1", "rank_in_l2",
              "pct_rank_in_l1", "stock_ml_rank", "stock_ml_weight", "corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr"],
             ["l1_id", "l2_id", "core_tier", "pure_tape_discovery_flag", "dragon_decouple_flag", "launch_l1_id"]),
            (CORR_ST_PATH, sbox / "stock_track_3d_corr_pit.parquet", ["code6", "l2_id"],
             ["corr_1m", "corr_3m", "corr_6m", "corr_1y", "peak_20d_corr", "up_follow_score", "corr_rank_in_stock"],
             ["l1_id", "pure_tape_discovery_flag"]),
            (CORR_TT_PATH, sbox / "track_track_3d_corr_pit.parquet", ["window", "track_a", "track_b"],
             ["corr", "co_up_rate", "lead_lag_1d"], ["same_l1"]),
            (REGIME_PATH, sbox / "mainline_wave_regime_pit.parquet", ["level", "l1_id", "track_id"],
             ["ret_1m", "ret_3m", "ex_ret_1m", "ex_ret_3m", "amt_share_1m", "rank_in_market"], ["regime_tag", "leader_code6"]),
        ]
        for fp, tp, kcs, ncs, ccs in checks:
            r = _compare_section(fp, tp, trunc_date, kcs, ncs, ccs)
            res["tables"].append(r)
            if not r["pass"]:
                res["pass"] = False
                res["errors"].extend([f"{r['file']}: {e}" for e in r["errors"]])
        # Also verify zero pre-2025-02 zsxq / override leakage in full table
        pit_full = pd.read_parquet(PIT_5Y_PATH)
        pre = pit_full[pit_full["as_of_date"] <= trunc_date]
        if "source_breakdown" in pre.columns:
            ovr_leak = pre["source_breakdown"].astype(str).str.contains(r'"override"\s*:\s*[1-9]', regex=True).sum()
            res["pre_2025_override_leak_rows"] = int(ovr_leak)
            if ovr_leak > 0:
                res["pass"] = False
                res["errors"].append(f"Override leaked into <= {trunc_date}: {ovr_leak} rows")
    finally:
        if not keep_sandbox and sbox.exists():
            shutil.rmtree(sbox, ignore_errors=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent Red-Team PIT Auditor & 5Y Backtest Validator")
    ap.add_argument("--mode", choices=["all", "truncate", "schema", "benchmarks", "independence", "backtest", "granularity"], default="all")
    ap.add_argument("--truncate-date", default="2024-12-31")
    ap.add_argument("--out-json", default="/tmp/audit_mainline_master_results.json")
    ap.add_argument("--keep-sandbox", action="store_true")
    args = ap.parse_args()

    out: dict[str, Any] = {"run_at": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": args.mode, "results": {}}
    need_mkt = args.mode in ("all", "backtest", "granularity")
    mkt_df, csi_map = (None, {})
    if need_mkt:
        t0 = time.time()
        mkt_df, _, csi_map = load_daily_market()
        out["mkt_load_sec"] = round(time.time() - t0, 1)

    if args.mode in ("all", "truncate"):
        out["results"]["audit1_truncate"] = audit_check1_truncation_zero_drift(args.truncate_date, args.keep_sandbox)
    if args.mode in ("all", "schema"):
        r2 = audit_check2_universe_and_redlines()
        out["results"]["audit2_schema"] = audit_check2_extra_tables(r2)
    if args.mode in ("all", "benchmarks"):
        out["results"]["audit3_benchmarks"] = audit_check3_golden_benchmarks()
    if args.mode in ("all", "independence"):
        out["results"]["audit4_independence"] = audit_check4_independence_vs_sw_kpl()
    if args.mode in ("all", "backtest"):
        out["results"]["audit5a_backtest"] = audit_check5a_pit_backtest(mkt_df, csi_map)
    if args.mode in ("all", "granularity"):
        out["results"]["audit5b_granularity"] = audit_check5b_granularity_tournament(mkt_df, csi_map)

    all_pass = all(v.get("pass", True) for v in out["results"].values())
    out["all_pass"] = all_pass
    out_p = Path(args.out_json)
    tmp_p = out_p.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    for k, v in out["results"].items():
        print(f"[{k}] PASS={v.get('pass')} errors={len(v.get('errors', []))}")
        for e in v.get("errors", [])[:10]:
            print("  ERR:", e)
    print(f"OVERALL PASS={all_pass} -> {out_p}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
