#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rot_audit_helpers.py — Branch stats, unlocked winners (>=15%), raw parquet, truncation & AST audits."""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
FINAL_DIR = THIS_DIR.parent / "l46_final_synthesis_audit_20261204"
if str(FINAL_DIR) not in sys.path:
    sys.path.insert(0, str(FINAL_DIR))

from l46_final_common import (  # noqa: E402
    A_DAILY_PQ, A_DELIST_PQ, CUTOFF_924_HI, CUTOFF_924_LO, IS_LO, VLT_LO,
    build_final_context, build_l45_queue, calc_fee_rates,
)
from rot_sim_engine import (  # noqa: E402
    BASE_T10_SPEC, apply_rot_variant, run_rot_variant_sim,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def rot_vs_nonrot_stats(tr: pd.DataFrame, lo: str, hi: str, exclude_924: bool = True) -> dict[str, Any]:
    """Compute ROT vs non-ROT trade counts, WR%, mean%, payoff, and avg hold."""
    if tr.empty:
        return {
            "rot_n": 0, "rot_wr_pct": 0.0, "rot_mean_pct": 0.0, "rot_hold": 0.0,
            "nonrot_n": 0, "nonrot_wr_pct": 0.0, "nonrot_mean_pct": 0.0, "nonrot_hold": 0.0,
            "by_branch": {},
        }
    ed = tr["entry_date"].astype(str)
    m = (ed >= lo) & (ed <= hi)
    if exclude_924:
        m &= ~((ed >= CUTOFF_924_LO) & (ed <= CUTOFF_924_HI))
    sub = tr.loc[m]

    def _agg(df_s: pd.DataFrame) -> dict[str, Any]:
        if df_s.empty:
            return {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "hold": 0.0, "comp_mult": 1.0}
        r = df_s["ret"].to_numpy(float)
        return {
            "n": int(len(df_s)),
            "wr_pct": round(float((r > 0).mean() * 100.0), 2),
            "mean_pct": round(float(np.mean(r) * 100.0), 2),
            "hold": round(float(df_s["hold_days"].mean()), 2),
            "comp_mult": round(float(np.prod(1.0 + r)), 4),
        }

    rot_s = _agg(sub[sub["strat"] == "ROT"])
    nr_s = _agg(sub[sub["strat"] != "ROT"])
    by_br = {str(br): _agg(g) for br, g in sub.groupby("strat", sort=True)}
    return {
        "rot_n": rot_s["n"], "rot_wr_pct": rot_s["wr_pct"],
        "rot_mean_pct": rot_s["mean_pct"], "rot_hold": rot_s["hold"],
        "nonrot_n": nr_s["n"], "nonrot_wr_pct": nr_s["wr_pct"],
        "nonrot_mean_pct": nr_s["mean_pct"], "nonrot_hold": nr_s["hold"],
        "by_branch": by_br,
    }


def verify_trades_raw_strict(tr: pd.DataFrame, rt_bps: float, allow_same_day_swap: bool) -> dict[str, Any]:
    """Verify every trade against raw parquets, checking same-day swaps and strict overlap."""
    if tr.empty:
        return {"n_checked": 0, "max_px_diff": 0.0, "max_ret_diff": 0.0, "same_day_swaps": 0, "strict_overlaps": 0, "vol_violations": 0}
    c_buy, c_sell = calc_fee_rates(rt_bps)
    req_tk = set(tr["ticker"].astype(str).tolist())
    req_dt = set(tr["entry_date"].astype(str).tolist()) | set(tr["exit_date"].astype(str).tolist())
    raw_map: dict[tuple[str, str], tuple[float, float, float]] = {}
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        df_r = pd.read_parquet(pq_p, columns=["date", "ticker", "open", "close", "adj_close", "volume"])
        df_r["ds"] = pd.to_datetime(df_r["date"]).dt.strftime("%Y-%m-%d")
        df_r = df_r[df_r["ticker"].isin(req_tk) & df_r["ds"].isin(req_dt)]
        for r in df_r.itertuples(index=False):
            cl = float(r.close)
            ac = float(r.adj_close) if (np.isfinite(r.adj_close) and r.adj_close > 0) else cl
            ao_raw = float(r.open) * (ac / cl) if cl > 0 else np.nan
            raw_map[(str(r.ds), str(r.ticker))] = (ao_raw, ac, float(r.volume))

    max_px_d, max_ret_d, vol_v, same_sw, overlaps = 0.0, 0.0, 0, 0, 0
    prev_ex = -999
    for r in tr.itertuples(index=False):
        if int(r.ent_t) == prev_ex:
            same_sw += 1
        elif int(r.ent_t) < prev_ex:
            overlaps += 1
        prev_ex = int(r.ex_t)
        is_eod = str(r.exit_reason) == "HOLDING_OPEN_EOD"
        k_in = (str(r.entry_date), str(r.ticker))
        k_ex = (str(r.exit_date), str(r.ticker))
        ao_i, _, v_i = raw_map[k_in]
        ao_x, ac_x, v_x = raw_map[k_ex]
        ex_px_r = ac_x if is_eod else ao_x
        ret_r = (ex_px_r * (1.0 - c_sell)) / (ao_i * (1.0 + c_buy)) - 1.0
        max_px_d = max(max_px_d, abs(ao_i - float(r.entry_adj_px)), abs(ex_px_r - float(r.exit_adj_px)))
        max_ret_d = max(max_ret_d, abs(ret_r - float(r.ret)))
        if v_i <= 0 or v_x <= 0:
            vol_v += 1

    assert overlaps == 0, f"Strict overlap violation: {overlaps}"
    assert max_px_d < 1e-4 and max_ret_d < 1e-6 and vol_v == 0, f"Raw audit error: {(max_px_d, max_ret_d, vol_v)}"
    if not allow_same_day_swap:
        assert same_sw == 0, f"Unexpected same-day swaps: {same_sw}"
    return {
        "n_checked": int(len(tr)), "max_px_diff": round(max_px_d, 8),
        "max_ret_diff": round(max_ret_d, 8), "same_day_swaps": same_sw,
        "strict_overlaps": overlaps, "vol_violations": vol_v,
    }


def extract_unlocked_winners(full_trades: dict[str, pd.DataFrame], base_eid: str = "E0_BASE") -> pd.DataFrame:
    """List every big winner (>= +15%) unlocked or lost vs E0_BASE across VAULT and IS+VAL."""
    tr_b = full_trades[base_eid].copy()
    tr_b["code"] = tr_b["code"].astype(str).str.zfill(6)
    base_map = {(str(r.entry_date), str(r.code)): r for r in tr_b.itertuples(index=False)}

    def _context_at(df_ref: pd.DataFrame, ent_d: str) -> str:
        ov = df_ref[(df_ref["entry_date"].astype(str) <= ent_d) & (df_ref["exit_date"].astype(str) > ent_d)]
        if ov.empty:
            ex_same = df_ref[df_ref["exit_date"].astype(str) == ent_d]
            if not ex_same.empty:
                r0 = ex_same.iloc[0]
                return f"SAME_DAY_EXIT({r0['strat']} {r0['code']}{r0['name']} {r0['ret_pct']:+.2f}%)"
            return "CASH"
        r0 = ov.iloc[0]
        return f"HOLDING({r0['strat']} {r0['code']}{r0['name']} {r0['entry_date']}->{r0['exit_date']} {r0['ret_pct']:+.2f}%)"

    rows: list[dict[str, Any]] = []
    for vid, tr_v in full_trades.items():
        if vid == base_eid:
            continue
        tr_v = tr_v.copy()
        tr_v["code"] = tr_v["code"].astype(str).str.zfill(6)
        v_map = {(str(r.entry_date), str(r.code)): r for r in tr_v.itertuples(index=False)}

        for k, rv in v_map.items():
            if float(rv.ret) < 0.15:
                continue
            rb = base_map.get(k)
            if rb is not None and float(rb.ret) >= 0.15:
                continue
            chg_type = "SAME_ENTRY_EXIT_UP" if rb is not None else "NEW_SLOT_WINNER"
            ctx_b = (
                f"SAME_ENTRY({rb.strat} {rb.code}{rb.name} {rb.ret_pct:+.2f}%)"
                if rb is not None else _context_at(tr_b, str(rv.entry_date))
            )
            rows.append({
                "variant": vid, "period": "VAULT" if str(rv.entry_date) >= VLT_LO else "IS+VAL",
                "status": "UNLOCKED", "change_type": chg_type,
                "entry_date": str(rv.entry_date), "signal_date": str(rv.signal_date), "exit_date": str(rv.exit_date),
                "code": str(rv.code), "name": str(rv.name), "strat": str(rv.strat),
                "ret_pct": float(rv.ret_pct), "hold_days": int(rv.hold_days), "exit_reason": str(rv.exit_reason),
                "counterpart_context": ctx_b,
            })

        for k, rb in base_map.items():
            if float(rb.ret) < 0.15:
                continue
            rv = v_map.get(k)
            if rv is not None and float(rv.ret) >= 0.15:
                continue
            chg_type = "SAME_ENTRY_EXIT_DOWN" if rv is not None else "LOST_SLOT_WINNER"
            ctx_v = (
                f"SAME_ENTRY({rv.strat} {rv.code}{rv.name} {rv.ret_pct:+.2f}%)"
                if rv is not None else _context_at(tr_v, str(rb.entry_date))
            )
            rows.append({
                "variant": vid, "period": "VAULT" if str(rb.entry_date) >= VLT_LO else "IS+VAL",
                "status": "LOST", "change_type": chg_type,
                "entry_date": str(rb.entry_date), "signal_date": str(rb.signal_date), "exit_date": str(rb.exit_date),
                "code": str(rb.code), "name": str(rb.name), "strat": str(rb.strat),
                "ret_pct": float(rb.ret_pct), "hold_days": int(rb.hold_days), "exit_reason": str(rb.exit_reason),
                "counterpart_context": ctx_v,
            })

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out = df_out.sort_values(["variant", "period", "status", "entry_date"], ascending=[True, False, False, True])
    return df_out


def verify_truncation_parity_all(
    variants: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Verify <= 2024-12-31 physical truncation parity across ALL variants (max_ret_diff == 0.0)."""
    ctx_tr = build_final_context("2024-12-31", "trunc")
    b_tr, rmaps_tr = ctx_tr["b"], ctx_tr["rmaps"]
    out: dict[str, Any] = {}
    for vid, vspec in variants.items():
        ap = apply_rot_variant(ctx_tr, BASE_T10_SPEC, vspec)
        qd = build_l45_queue(
            b_tr, ap["sc"], ap["tier"], ap["top_k"], BASE_T10_SPEC, rmaps_tr, "2024-12-31",
            hd_arr=ap["hd"], br_arr=ap["br"],
        )
        rt = run_rot_variant_sim(
            b_tr["px"], qd, vspec, ap["np_flag"], BASE_T10_SPEC["exit"],
            IS_LO, "2024-12-31", 30.0, 95.0, ap["yield_thr"], True, -2.0, 4.5,
        )
        tr_t = rt["trades"]
        tr_t = tr_t[tr_t["exit_reason"] != "HOLDING_OPEN_EOD"] if not tr_t.empty else tr_t
        tr_f = full_trades[vid]
        tr_f = tr_f[(tr_f["exit_date"].astype(str) <= "2024-12-31") & (tr_f["exit_reason"] != "HOLDING_OPEN_EOD")] if not tr_f.empty else tr_f
        same_n = len(tr_t) == len(tr_f)
        max_d, same_tk, same_dt = 0.0, False, False
        if same_n and len(tr_t) > 0:
            same_tk = bool((tr_t["code"].astype(str).to_numpy() == tr_f["code"].astype(str).to_numpy()).all())
            same_dt = bool((tr_t["entry_date"].astype(str).to_numpy() == tr_f["entry_date"].astype(str).to_numpy()).all())
            max_d = float(np.max(np.abs(tr_t["ret"].to_numpy(float) - tr_f["ret"].to_numpy(float))))
        exact = bool(same_n and same_tk and same_dt and max_d < 1e-9)
        out[vid] = {
            "n_trunc": int(len(tr_t)), "n_full": int(len(tr_f)),
            "exact_match": exact, "max_ret_diff": round(max_d, 10),
        }
    return out


def audit_ast_compliance_local() -> dict[str, Any]:
    """Scan all python scripts in this folder for D12/fwd/qoq/RO compliance."""
    py_files = sorted(THIS_DIR.glob("*.py"))
    yf_hits, fwd_hits, qoq_hits, sqlite_non_ro = 0, 0, 0, 0
    bad_yf = "yf" + "inance"
    pat_fwd = re.compile(r"\bfw" + r"d_[a-zA-Z0-9_]+\b")
    pat_qoq = re.compile(r"\bfund_cnt_" + r"qoq\b")
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "audit_ast_compliance_local":
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Import):
                    yf_hits += sum(1 for a in sub.names if bad_yf in a.name)
                elif isinstance(sub, ast.ImportFrom):
                    if sub.module and bad_yf in sub.module:
                        yf_hits += 1
        txt_chk = src.split("\ndef audit_ast_compliance_local")[0] if fp.name == "rot_audit_helpers.py" else src
        fwd_hits += len(pat_fwd.findall(txt_chk))
        qoq_hits += len(pat_qoq.findall(txt_chk))
        if "sqlite3.connect" in src and "?mode=ro" not in src:
            sqlite_non_ro += 1
    prod_dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "sim-portfolio/backtests_astock/v3_long_term_strategy", "sim-portfolio/portfolio_state.json"],
        text=True,
    ).strip()
    assert yf_hits == 0 and fwd_hits == 0 and qoq_hits == 0 and sqlite_non_ro == 0
    return {
        "n_files_scanned": len(py_files),
        "files": [p.name for p in py_files],
        "yfinance": yf_hits, "fwd_cols": fwd_hits, "fund_cnt_qoq": qoq_hits,
        "sqlite_non_ro": sqlite_non_ro, "prod_dir_untouched": (prod_dirty == ""), "compliant": True,
    }
