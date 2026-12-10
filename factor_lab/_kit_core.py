#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_kit_core.py — Core PIT data loaders, Gate 0 auditor, D15 metrics, and Gate 6 factor registry."""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden in A-share factor_lab"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
LAB_DIR = SIM / "factor_lab"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
REG_JSONL = LAB_DIR / "FACTOR_REGISTRY.jsonl"
REG_MD = LAB_DIR / "FACTOR_REGISTRY.md"
FEE_RT = 0.0080

BASE_SFC_COLS = [
    "date", "code6", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
    "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct",
    "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
]


def load_csi300() -> tuple[dict[str, float], dict[str, str], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(px.keys())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    ret = {dts[i]: (px[dts[i]] / px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if px[dts[i - 1]] > 0}
    return px, d2prev, ret


def load_sfc(extra_cols: list[str] | None = None, mkts: tuple[str, ...] = ("SH10", "SZ10", "20cm")) -> pd.DataFrame:
    cols = list(dict.fromkeys(BASE_SFC_COLS + (extra_cols or [])))
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    if mkts:
        df = df[df["mkt"].isin(mkts)].copy()
    return df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)


def d15_eval(df: pd.DataFrame, c300: dict[str, float], d2prev: dict[str, str], label: str, rank_col: str = "t1_amt_yi") -> dict[str, Any]:
    if df.empty:
        return {"label": label, "n_raw": 0, "days": 0, "n_slot": 0}
    r_raw = df["net_ret"].to_numpy(float) * 100.0
    g_day = df.groupby("buy_date")["net_ret"].mean() * 100.0
    top1 = df.sort_values(["buy_date", rank_col], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
    taken, cur_ed = [], ""
    for r in top1.itertuples(index=False):
        if not cur_ed or r.buy_date > cur_ed:
            taken.append(r)
            cur_ed = str(r.exit_date)[:10]
    tdf = pd.DataFrame(taken)
    rs = tdf["net_ret"].to_numpy(float) * 100.0
    nav = float(np.prod(1.0 + rs / 100.0))
    lo_d, hi_d = str(tdf["buy_date"].min()), str(tdf["exit_date"].max())
    dts = sorted(d for d in c300 if lo_d <= d <= hi_d)
    p0 = d2prev.get(dts[0], dts[0]) if dts else ""
    c3 = (c300[dts[-1]] / c300[p0]) if (len(dts) >= 2 and p0 in c300 and c300[p0] > 0) else 1.0
    w, l = r_raw[r_raw > 0], r_raw[r_raw <= 0]
    plr_raw = float(w.mean() / abs(l.mean())) if len(w) and len(l) else (99.0 if len(w) else 0.0)
    eq = np.cumprod(1.0 + rs / 100.0)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0) if len(eq) else 0.0
    return {
        "label": label, "n_raw": int(len(df)), "days": int(len(g_day)),
        "raw_wr%": round(float((r_raw > 0).mean() * 100.0), 1),
        "dew_avg%": round(float(g_day.mean()), 2),
        "dew_wr%": round(float((g_day > 0).mean() * 100.0), 1),
        "raw_plr": round(plr_raw, 2),
        "bl7%": round(float((r_raw <= -7.0).mean() * 100.0), 1),
        "n_slot": int(len(tdf)), "slot_wr%": round(float((rs > 0).mean() * 100.0), 1),
        "slot_avg%": round(float(rs.mean()), 2),
        "nav80x": round(nav, 2), "mdd80%": round(mdd, 2),
        "c300x": round(c3, 3), "ex300x": round(nav / max(c3, 1e-6), 2),
    }


def run_gate0_pit_audit(
    sfc: pd.DataFrame,
    factor_cols: list[str],
    factor_meta: dict[str, Any],
    is_sparse_event: bool = False,
    truncation_fn: Any | None = None,
) -> dict[str, Any]:
    """Gate 0: Data completeness, 2-era continuity, latest-date alignment, and truncation drift."""
    assert "yfinance" not in sys.modules, "D12 VIOLATION"
    issues: list[str] = []
    for k in ("fid", "name", "hypothesis", "expected_dir", "time_class"):
        if not str(factor_meta.get(k) or "").strip():
            issues.append(f"缺少必填元数据字段: {k}")
    sub = sfc[(sfc["date"] >= "2021-02-01") & (sfc["listed_days"].fillna(0) > 20) & (~sfc["is_st"].fillna(False))]
    cov_map: dict[str, dict[str, float]] = {}
    for fc in factor_cols:
        if fc not in sub.columns:
            issues.append(f"缺少因子列: {fc}")
            continue
        s_all = sub[fc]
        s21 = sub.loc[sub["date"] < "2025-01-01", fc]
        s25 = sub.loc[sub["date"] >= "2025-01-01", fc]
        c_all, c21, c25 = float(s_all.notna().mean()), float(s21.notna().mean()), float(s25.notna().mean())
        cov_map[fc] = {"all": round(c_all * 100, 2), "21_24": round(c21 * 100, 2), "25_26": round(c25 * 100, 2)}
        if not is_sparse_event:
            if c21 < 0.95 or c25 < 0.95:
                issues.append(f"{fc} 非空覆盖率不足95% (21-24={c21*100:.1f}%, 25-26={c25*100:.1f}%)")
        elif c21 == 0.0 or c25 == 0.0:
            issues.append(f"{fc} 存在跨期断档 (21-24={c21*100:.1f}%, 25-26={c25*100:.1f}%)")

    trunc_drift = 0.0
    if truncation_fn is not None:
        cut_sfc = sfc[sfc["date"] <= "2024-12-31"].reset_index(drop=True).copy()
        cut_out = truncation_fn(cut_sfc)
        for fc in factor_cols:
            if fc in cut_out.columns and fc in sfc.columns and pd.api.types.is_numeric_dtype(sfc[fc]):
                a = sfc.loc[sfc["date"] <= "2024-12-31", fc].fillna(0.0).to_numpy(float)
                b = cut_out[fc].fillna(0.0).to_numpy(float)
                trunc_drift = max(trunc_drift, float(np.max(np.abs(a - b)))) if len(a) == len(b) else 999.0
        if trunc_drift > 1e-6:
            issues.append(f"2024-12-31物理截断漂移超标: {trunc_drift:.6g}")

    asof = str(sfc["date"].max())
    return {
        "gate": "Gate0_PIT",
        "pass": len(issues) == 0,
        "data_as_of_date": asof,
        "coverage_pct": cov_map,
        "truncation_drift": round(trunc_drift, 8),
        "issues": issues,
    }


def register_factor(record: dict[str, Any]) -> None:
    """Upsert factor audit record into FACTOR_REGISTRY.jsonl by fid and rebuild FACTOR_REGISTRY.md."""
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if REG_JSONL.exists():
        for ln in REG_JSONL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    rec = dict(record)
    rec.setdefault("updated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    fid = str(rec["fid"])
    replaced = False
    for i, r in enumerate(rows):
        if str(r.get("fid")) == fid:
            rows[i] = rec
            replaced = True
            break
    if not replaced:
        rows.append(rec)
    rows.sort(key=lambda x: str(x.get("fid", "")))
    REG_JSONL.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    rebuild_registry_md(rows)


def rebuild_registry_md(rows: list[dict[str, Any]]) -> None:
    lines = [
        "# A 股短线新因子回测永久登记账本（`FACTOR_REGISTRY`）",
        "",
        "> 由 `astock` 与 `astock2` 共用，凡跑完标准新因子回测无论通过或证伪一律登记于此，永久避免重复踩坑。",
        "",
        "| 编号 | 日期 | 因子名称 | 时间类 | 终局裁决 | 过关进度 | 核心实证结论与死因 | 脚本/归档路径 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.get('fid','')}` | {r.get('date','')} | {r.get('name','')} | {r.get('time_class','')} | "
            f"**{r.get('verdict','')}** | {r.get('gates_passed','')} | {r.get('summary','')} | `{r.get('artifact_path','')}` |"
        )
    REG_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
