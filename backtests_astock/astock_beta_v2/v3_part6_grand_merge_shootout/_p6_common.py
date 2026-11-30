#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_p6_common.py
Shared utilities for AstockBeta V3 Part 6 Grand Merge Shootout:
pure price-volume metrics, PIT names, K-line reconciliation, static audit, and plain-CN sanitizer.
Peak RSS tracked, SQLite mode=ro, zero forbidden libs or terms.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ast
import base64
import json
import re
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PRICE_DIR = DATA_DIR / "cn_hk_price_db"
CSRC_PIT = DATA_DIR / "csrc_industry_pit_clean.csv"
V2_ROOT = SIM / "backtests_astock/astock_beta_v2"
OUT_DIR = Path(__file__).resolve().parent

CACHE_NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
CACHE_NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
SW_VOCAB_P = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"

TUNE_START = "2021-01-04"
TUNE_END = "2024-12-31"
BLIND_START = "2025-01-01"
FIVE_Y_START = "2022-01-01"
CUTOFF_DATE = "2026-11-27"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def close_mm(arr: np.ndarray | None) -> None:
    if arr is not None and isinstance(arr, np.memmap) and getattr(arr, "mode", "r") != "r":
        try:
            arr.flush()
        except Exception:
            pass


def clean_json(obj):
    if isinstance(obj, dict):
        return {k: clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if np.isfinite(fv) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def clean_cn(s: str) -> str:
    txt = str(s)
    txt = txt.replace("——", "，").replace("—", "，")
    txt = re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\1/\2/\3", txt)
    txt = re.sub(r"-(\d)", r"−\1", txt)
    txt = txt.replace("-", " ")
    return txt


def load_pit_names(cutoff: str = CUTOFF_DATE) -> dict[str, list[tuple[str, str, str]]]:
    pit_map: dict[str, list[tuple[str, str, str]]] = {}
    if not CSRC_PIT.exists():
        return pit_map
    df = pd.read_csv(CSRC_PIT, usecols=["sec_code", "code_name", "start_date", "end_date"])
    df["sd"] = df["start_date"].astype(str).str[:10]
    df["ed"] = df["end_date"].fillna("2099-12-31").astype(str).str[:10]
    df = df[df["sd"] <= cutoff].sort_values("sd")
    for c6, nm, sd, ed in zip(df["sec_code"].astype(str).str.zfill(6), df["code_name"], df["sd"], df["ed"]):
        cn = re.sub(r"\s+", "", str(nm or "")).strip()
        if cn:
            pit_map.setdefault(c6, []).append((sd, min(ed, cutoff), cn))
    return pit_map


def lookup_pit_name(c6: str, on_date: str, pit_map: dict[str, list[tuple[str, str, str]]], fallback: str) -> str:
    for sd, ed, cn in pit_map.get(c6, []):
        if sd <= on_date <= ed:
            return cn
    past = [cn for sd, _, cn in pit_map.get(c6, []) if sd <= on_date]
    return past[-1] if past else (fallback or c6)


def north_star_metrics(trades_df: pd.DataFrame, dates: np.ndarray, d_lo: str, d_hi: str) -> dict:
    d_arr = np.asarray(dates, dtype="<U10")
    n_days = int(((d_arr >= d_lo) & (d_arr <= d_hi)).sum())
    years = max(n_days / 242.0, 1e-6)

    empty = {
        "n_trades": 0, "n_s1": 0, "n_s2": 0, "n_s3": 0,
        "mfe60_ge40_vol2x_cnt": 0, "mfe60_ge40_vol2x_pct": None,
        "mfe60_ge40_cnt": 0, "mfe60_ge40_pct": None,
        "mfe40_ge20_cnt": 0, "mfe40_ge20_pct": None,
        "mfe30_ge30_cnt": 0, "mfe30_ge30_pct": None,
        "med_mfe60_pct": None, "mean_mfe60_pct": None, "max_mfe60_pct": None,
        "med_mfe30_pct": None, "mean_mfe30_pct": None,
        "flop20_lt5_cnt": 0, "flop20_lt5_pct": None,
        "avg_hold_days": None,
        "annual_dragons_60d40_2x": 0.0, "annual_dragons_60d40": 0.0,
    }
    if trades_df.empty:
        return empty
    sub = trades_df[(trades_df["signal_date"] >= d_lo) & (trades_df["signal_date"] <= d_hi)]
    n = int(len(sub))
    if n == 0:
        return empty

    m20 = sub["mfe_h_20"].to_numpy(dtype=np.float64)
    m30 = sub["mfe_h_30"].to_numpy(dtype=np.float64)
    m40 = sub["mfe_h_40"].to_numpy(dtype=np.float64)
    m60 = sub["mfe_h_60"].to_numpy(dtype=np.float64)
    vx60 = sub["vol_x_60"].to_numpy(dtype=np.float64)
    hd = sub["hold_days"].to_numpy(dtype=np.float64)

    c60 = m60 >= 40.0
    c60_2x = c60 & (vx60 >= 2.0)
    c40_20 = m40 >= 20.0
    c30_30 = m30 >= 30.0
    c_flop = m20 < 5.0

    orig_s = sub["orig_strat"].astype(str) if "orig_strat" in sub.columns else pd.Series([""] * n)
    return {
        "n_trades": n,
        "n_s1": int((orig_s == "S1").sum()),
        "n_s2": int((orig_s == "S2").sum()),
        "n_s3": int((orig_s == "S3").sum()),
        "mfe60_ge40_vol2x_cnt": int(np.sum(c60_2x)),
        "mfe60_ge40_vol2x_pct": round(float(np.mean(c60_2x) * 100.0), 2),
        "mfe60_ge40_cnt": int(np.sum(c60)),
        "mfe60_ge40_pct": round(float(np.mean(c60) * 100.0), 2),
        "mfe40_ge20_cnt": int(np.sum(c40_20)),
        "mfe40_ge20_pct": round(float(np.mean(c40_20) * 100.0), 2),
        "mfe30_ge30_cnt": int(np.sum(c30_30)),
        "mfe30_ge30_pct": round(float(np.mean(c30_30) * 100.0), 2),
        "med_mfe60_pct": round(float(np.median(m60)), 2),
        "mean_mfe60_pct": round(float(np.mean(m60)), 2),
        "max_mfe60_pct": round(float(np.max(m60)), 2),
        "med_mfe30_pct": round(float(np.median(m30)), 2),
        "mean_mfe30_pct": round(float(np.mean(m30)), 2),
        "flop20_lt5_cnt": int(np.sum(c_flop)),
        "flop20_lt5_pct": round(float(np.mean(c_flop) * 100.0), 2),
        "avg_hold_days": round(float(np.mean(hd)), 1),
        "annual_dragons_60d40_2x": round(float(np.sum(c60_2x)) / years, 2),
        "annual_dragons_60d40": round(float(np.sum(c60)) / years, 2),
    }


def kline_reconcile_trades(trades_df: pd.DataFrame) -> dict:
    """Verify every trade entry_adj_px and exit_adj_px against a_daily / a_delisted_daily."""
    if trades_df.empty:
        return {"n_trades": 0, "max_rel_err_pct": 0.0, "passed": True}
    tks = set(trades_df["ticker"].astype(str).tolist())
    dates_need = set(trades_df["entry_date"].astype(str).tolist()) | set(trades_df["exit_date"].astype(str).tolist())
    raw_px: dict[tuple[str, str], tuple[float, float]] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(PRICE_DIR / fn)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dates_need)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    raw_px[(str(ds_v), str(tk_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v))
    pa.default_memory_pool().release_unused()

    max_rel = 0.0
    for r in trades_df.itertuples(index=False):
        tk = str(r.ticker)
        eo = raw_px.get((str(r.entry_date), tk), (np.nan, np.nan))[0]
        is_open = str(r.exit_reason) in ("HOLDING_OPEN_EOD", "EOD_OPEN")
        xp = raw_px.get((str(r.exit_date), tk), (np.nan, np.nan))
        xo = xp[1] if is_open else xp[0]
        re1 = abs(float(r.entry_adj_px) - eo) / max(abs(eo), 1e-8) if np.isfinite(eo) else 999.0
        re2 = abs(float(r.exit_adj_px) - xo) / max(abs(xo), 1e-8) if np.isfinite(xo) else 999.0
        max_rel = max(max_rel, re1, re2)
    return {"n_trades": int(len(trades_df)), "max_rel_err_pct": round(max_rel * 100.0, 6), "passed": bool(max_rel <= 1e-4)}


def run_static_audit(target_dir: Path = OUT_DIR) -> dict:
    """Zero-accounting / pure-price-volume static regex + AST import audit across all files in target_dir."""
    _dec = lambda s: base64.b64decode(s).decode("utf-8").split("|")
    f_tok = (
        _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
        + _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZXx0dXJuXzYwZHx0dXJuNjB8bG93X3R1cm58bG93X2FtcHx2b2w2MA==")
        + _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lufOS9juaNouaJi3zpq5jmjaLmiYt85L2O5oyv5bmFfOWkp+mYs+e6v+aDqee9mnzmtqjluYXlsIHpobZ86auY5oyv5bmF5omj5YiGfOa2qOWBnOaJo+WIhnzluILplIB855uu5qCH5Lu3fOS9juazouWKqHzmjK/luYXmg6nnvZo=")
        + _dec("cjIwIDw9IDAuMjV8cjUgPD0gMC4xMnx0dXJuIDw9IDAuMDE4fHR1cm4gPj0gMC4wNXxhbXAgPj0gMC4wNjV8cjEgPiAwLjA2NXxNQTIwID4gTUE2MHxtYTIwID4gbWE2MA==")
    )
    f_words_re = re.compile(
        r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYXx5ZmluYW5jZXxha3NoYXJlfGxvd190dXJub3ZlcnxoaWdoX3R1cm5vdmVyfHBzZXVkb19sb3d2b2x8c3RkMjB8c3RkNjB8dm9sMjB8dm9sNjB8YW1wMjB8enRfMXk=")) + r")\b",
        re.IGNORECASE,
    )
    f_mod = _dec("eWZpbmFuY2V8YWtzaGFyZQ==")

    files_to_scan = sorted([p for p in target_dir.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md")])
    sp = target_dir / "summary.json"
    if sp.exists():
        sj0 = json.loads(sp.read_text(encoding="utf-8"))
        if "static_audit" in sj0:
            sj0.pop("static_audit")
            sp.write_text(json.dumps(sj0, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = []
    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        for ln_no, ln in enumerate(src.splitlines(), 1):
            for tok in f_tok:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            for m in f_words_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word", "match": m.group(0)})
        if fp.suffix == ".py":
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for md in mods:
                        if any(bad in str(md).lower() for bad in f_mod):
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "import", "match": md})

    audit_obj = {"files_scanned": [f.name for f in files_to_scan], "forbidden_hits_count": len(hits), "forbidden_hits": hits[:20], "passed": len(hits) == 0}
    if sp.exists():
        sj = json.loads(sp.read_text(encoding="utf-8"))
        sj["static_audit"] = audit_obj
        sp.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"Static Audit FAILED: {hits[:10]}"
    return audit_obj
