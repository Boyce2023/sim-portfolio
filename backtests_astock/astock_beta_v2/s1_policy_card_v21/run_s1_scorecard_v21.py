#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s1_scorecard_v21.py
Strategy 1 V2.1 Exit-Tree Verification & Transparent Scorecard Engine.
Strictly locks V2 entry scorecard (run_s1_scorecard_v2.py) and zero-financial caches.
Supports --phase {main,trunc,static_audit,all,_trunc_worker}.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import base64
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

V21_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V2_CARD_DIR = SIM / "backtests_astock/astock_beta_v2/s1_policy_card"
V1_CARD_DIR = SIM / "backtests_astock/astock_beta_v1/s1_policy_card"
COMMON_DIR = SIM / "backtests_astock/astock_beta_v1/common"
S1_NOFIN_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"

for _p in (str(V21_DIR), str(V2_CARD_DIR), str(V1_CARD_DIR), str(COMMON_DIR), str(S1_NOFIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nofin_cache_builder as ncb  # noqa: E402
import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as v2  # noqa: E402
from s1_v21_ablation import run_2021_2024_ablation, simulate_with_cache  # noqa: E402
from s1_v21_exits import EXIT_NAMES  # noqa: E402
from trade_metrics import evaluate_trades  # noqa: E402
from recall_eval import evaluate_recall  # noqa: E402

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

LOCKED_EXIT_TREE = "X0_V2_BASE"
V21_EXTRA_DIR = V21_DIR / "_cache_v21_extra"


def _collect_day_cands(env: scd.S1CardEnv, pos180_mm: np.ndarray, start_date: str, end_date: str, thr: int = 133) -> tuple[dict, int, int]:
    dates = env.dates_ev
    t_start = int(np.searchsorted(dates, start_date, side="left"))
    t_end = int(np.searchsorted(dates, end_date, side="right")) - 1
    sched = env.macro["sched_valve"]
    day_cands: dict[int, list[dict]] = {}
    for tc in range(t_start, t_end):
        if sched[tc] == 0 or env.macro["w1_exempt"][tc] <= 0:
            continue
        cands, _ = v2.score_day_candidates_v2(env, pos180_mm, tc, allow_bj=False)
        passing = [c for c in cands if c["score"] >= thr]
        if passing:
            day_cands[tc] = passing
    return day_cands, t_start, t_end


def run_phase_main() -> dict:
    t0 = time.time()
    pos180_p = v2.ensure_pos180_cache(v2.BASE_CACHE_DIR, v2.EXTRA_CACHE_DIR, V21_EXTRA_DIR)
    env = scd.S1CardEnv(v2.BASE_CACHE_DIR, v2.EXTRA_CACHE_DIR)
    pos180_mm = np.load(pos180_p, mmap_mode="r")
    pit_names = v2.load_pit_names(env.cutoff_date)
    c3 = env.macro["csi300_cc_ret"]

    # 1. Strictly 2021-2024 ONLY exit ablation (core + broad >=115 + >=125)
    df_abl, abl_meta = run_2021_2024_ablation(env, pos180_mm, pit_names)
    df_abl.to_csv(V21_DIR / "exit_ablation_2021_2024.csv", index=False, encoding="utf-8-sig")

    # 2. Run locked V2.1 (X0_V2_BASE) across full 2021-2026 (one-shot blind test on 2025-2026)
    day_cands_full, t_start, t_end = _collect_day_cands(env, pos180_mm, v2.TUNE_START, env.cutoff_date, v2.ENTRY_THRESHOLD)
    tr_30, nav_30 = simulate_with_cache(env, day_cands_full, pit_names, t_start, t_end, 30, v2.ENTRY_THRESHOLD, LOCKED_EXIT_TREE)
    tr_80, nav_80 = simulate_with_cache(env, day_cands_full, pit_names, t_start, t_end, 80, v2.ENTRY_THRESHOLD, LOCKED_EXIT_TREE)

    tm_res = evaluate_trades(tr_30, fee_round_trip=0.003)
    tm_df = pd.DataFrame(tm_res["trades"])
    merge_cols = [
        "trade_idx", "pool_size", "pool_percentile", "is_true_dragon",
        "top1_ticker", "top1_name", "top1_ret_pct", "top5_median_ret_pct",
        "top20_median_ret_pct", "gap_to_top1_pct", "gap_to_top5_med_pct", "gap_to_top20_med_pct",
    ]
    tr_30["trade_idx"] = np.arange(len(tr_30))
    tr_full = tr_30.merge(tm_df[merge_cols], on="trade_idx", how="left").drop(columns=["trade_idx"])
    tr_full.to_csv(V21_DIR / "trades_2021_2026.csv", index=False, encoding="utf-8-sig")
    tr_full[tr_full["signal_date"] >= v2.DISPLAY_5Y_START].to_csv(V21_DIR / "trades_5y.csv", index=False, encoding="utf-8-sig")

    # 3. Post-hoc diagnostic ONLY on blind window (never used for selection)
    blind_diag = {}
    for nm in EXIT_NAMES:
        tr_b, nav_b = simulate_with_cache(env, day_cands_full, pit_names, t_start, t_end, 30, v2.ENTRY_THRESHOLD, nm)
        sub_b = tr_b[tr_b["signal_date"] >= v2.BLIND_START][["signal_date", "ticker", "name", "hold_days", "ret_pct", "peak_close_pct", "peak_high_pct", "reason"]].to_dict(orient="records")
        blind_diag[nm] = {
            "stats": v2.window_stats(tr_b, nav_b, c3, env.dates_ev, v2.BLIND_START, env.cutoff_date, 30),
            "trades": sub_b,
        }

    # 4. Generate Monday 2026/11/30 operation card inside V21_DIR
    v2.V2_CARD_DIR = V21_DIR
    monday_obj = v2.build_monday_20261130(env, pos180_mm, pit_names)
    mon_p = V21_DIR / "monday_20261130.md"
    mon_txt = mon_p.read_text(encoding="utf-8").replace("V2 实盘操作卡", "V2.1 实盘操作卡（锁定卖点：20 日窗口 + 高潮情绪熔断）").replace(">-", ">−")
    mon_p.write_text(mon_txt, encoding="utf-8")

    rec_all = evaluate_recall(tr_full, min_hold_days=5, years=(2021, 2022, 2023, 2024, 2025, 2026))
    rec_clean = {k: v for k, v in rec_all.items() if k != "caught_details"}
    rec_clean["caught_count"] = len(rec_all["caught_details"])
    rec_clean["caught_details"] = rec_all["caught_details"]

    pd.DataFrame({"date": env.dates_ev, "daily_ret": nav_30}).to_parquet(V21_DIR / "daily_nav_30bps.parquet", index=False)
    nav_tot = float(np.prod(1.0 + nav_30) - 1.0)
    tr_tot = float(np.prod(1.0 + tr_full["ret"].to_numpy(dtype=np.float64)) - 1.0)
    assert abs(nav_tot - tr_tot) < 1e-9, f"NAV vs Trade prod mismatch: {nav_tot} vs {tr_tot}"

    summary = {
        "strategy_id": "S1_POLICY_CARD_V21",
        "cutoff_date": env.cutoff_date,
        "window": "2021-01-01 to 2026-11-27",
        "entry_scorecard": "LOCKED_IDENTICAL_TO_V2 (base=50, thr=133, 09:25 diff gap)",
        "locked_exit_tree": LOCKED_EXIT_TREE,
        "tuning_2021_2024_30bps": v2.window_stats(tr_full, nav_30, c3, env.dates_ev, v2.TUNE_START, v2.TUNE_END, 30),
        "tuning_2021_2024_80bps": v2.window_stats(tr_80, nav_80, c3, env.dates_ev, v2.TUNE_START, v2.TUNE_END, 80),
        "blind_2025_2026_30bps": v2.window_stats(tr_full, nav_30, c3, env.dates_ev, v2.BLIND_START, env.cutoff_date, 30),
        "blind_2025_2026_80bps": v2.window_stats(tr_80, nav_80, c3, env.dates_ev, v2.BLIND_START, env.cutoff_date, 80),
        "display_5y_2022_2026_30bps": v2.window_stats(tr_full, nav_30, c3, env.dates_ev, v2.DISPLAY_5Y_START, env.cutoff_date, 30),
        "display_5y_2022_2026_80bps": v2.window_stats(tr_80, nav_80, c3, env.dates_ev, v2.DISPLAY_5Y_START, env.cutoff_date, 80),
        "full_2021_2026_30bps": v2.window_stats(tr_full, nav_30, c3, env.dates_ev, v2.TUNE_START, env.cutoff_date, 30),
        "full_2021_2026_80bps": v2.window_stats(tr_80, nav_80, c3, env.dates_ev, v2.TUNE_START, env.cutoff_date, 80),
        "exit_ablation_2021_2024": abl_meta["ablation_rows"],
        "blind_2025_2026_posthoc_diag": blind_diag,
        "recall_eval": rec_clean,
        "kline_recon": v2.kline_reconcile(tr_full),
        "monday_20261130": monday_obj,
        "peak_rss_mb": v2.rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (V21_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    ncb._close_mm(pos180_mm)
    env.close()
    print(f"[V2.1 Main] Done in {summary['elapsed_sec']}s RSS={summary['peak_rss_mb']} MB | Locked={LOCKED_EXIT_TREE}")
    return summary


def _trunc_worker(trunc_dir_str: str) -> None:
    trunc_dir = Path(trunc_dir_str)
    b_t, e_t, v_t = trunc_dir / "_base_trunc", trunc_dir / "_extra_trunc", trunc_dir / "_v21_trunc"
    ncb.build_nofin_cache(b_t, cutoff_date="2024-12-31")
    scd.build_extra_cache(b_t, e_t, cutoff_date="2024-12-31")
    pos_p = v2.ensure_pos180_cache(b_t, e_t, v_t, force=True)

    env = scd.S1CardEnv(base_cdir=b_t, extra_cdir=e_t)
    pos_mm = np.load(pos_p, mmap_mode="r")
    pit_names = v2.load_pit_names("2024-12-31")
    dc, ts, te = _collect_day_cands(env, pos_mm, v2.TUNE_START, "2024-12-31", v2.ENTRY_THRESHOLD)
    tr_df, nav_ret = simulate_with_cache(env, dc, pit_names, ts, te, 30, v2.ENTRY_THRESHOLD, LOCKED_EXIT_TREE)
    tr_df.to_csv(trunc_dir / "trunc_trades.csv", index=False)
    np.save(trunc_dir / "trunc_nav_ret.npy", nav_ret)
    (trunc_dir / "trunc_dates.json").write_text(json.dumps(env.dates_ev.tolist()), encoding="utf-8")
    (trunc_dir / "trunc_rss.json").write_text(json.dumps({"peak_rss_mb": v2.rss_mb()}), encoding="utf-8")
    ncb._close_mm(pos_mm)
    env.close()


def run_phase_trunc() -> dict:
    t0 = time.time()
    trunc_dir = Path("/tmp/s1_card_v21_trunc_20241231")
    if trunc_dir.exists():
        shutil.rmtree(trunc_dir)
    trunc_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "_trunc_worker", "--trunc-dir", str(trunc_dir)]
    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(cmd, env=env_sub, check=True, capture_output=True, text=True)

    tr_trunc = pd.read_csv(trunc_dir / "trunc_trades.csv")
    nav_trunc = np.load(trunc_dir / "trunc_nav_ret.npy")
    dates_trunc = json.loads((trunc_dir / "trunc_dates.json").read_text(encoding="utf-8"))
    rss_child = json.loads((trunc_dir / "trunc_rss.json").read_text(encoding="utf-8")).get("peak_rss_mb", 0.0)

    tr_full = pd.read_csv(V21_DIR / "trades_2021_2026.csv")
    tr_full_sub = tr_full[(tr_full["signal_date"] <= "2024-12-31") & (tr_full["exit_date"] <= "2024-12-31")].reset_index(drop=True)
    nav_full_df = pd.read_parquet(V21_DIR / "daily_nav_30bps.parquet")
    nav_full_sub = nav_full_df[nav_full_df["date"] <= "2024-12-31"].sort_values("date").reset_index(drop=True)
    assert list(nav_full_sub["date"]) == list(dates_trunc), "Truncated calendar mismatch"

    nav_full_arr = nav_full_sub["daily_ret"].to_numpy(dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(nav_full_arr - nav_trunc)))
    cum_diff = abs(float(np.prod(1.0 + nav_full_arr) - 1.0) - float(np.prod(1.0 + nav_trunc) - 1.0))
    cols_cmp = ["signal_date", "entry_date", "exit_date", "ticker", "reason", "score"]
    mismatches = abs(len(tr_full_sub) - len(tr_trunc)) + 100 if len(tr_full_sub) != len(tr_trunc) else sum(
        1 for i in range(len(tr_full_sub))
        if any(str(tr_full_sub.iloc[i][c]) != str(tr_trunc.iloc[i][c]) for c in cols_cmp)
        or abs(float(tr_full_sub.iloc[i]["ret"]) - float(tr_trunc.iloc[i]["ret"])) > 1e-12
    )
    shutil.rmtree(trunc_dir, ignore_errors=True)
    proof = {
        "cutoff_date": "2024-12-31", "trunc_dates_count": len(dates_trunc),
        "n_trades_full_le_20241231": int(len(tr_full_sub)), "n_trades_trunc": int(len(tr_trunc)),
        "trade_mismatches": int(mismatches), "max_abs_diff": max_abs_diff, "cum_ret_abs_diff": cum_diff,
        "child_peak_rss_mb": rss_child, "parent_peak_rss_mb": v2.rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1), "passed": bool(max_abs_diff == 0.0 and mismatches == 0),
    }
    sp = V21_DIR / "summary.json"
    if sp.exists():
        sj = json.loads(sp.read_text(encoding="utf-8"))
        sj["truncation_20241231"] = proof
        sp.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert proof["passed"], f"Truncation proof FAILED: {proof}"
    print(f"[Trunc Proof] PASS max_abs_diff={max_abs_diff} trade_mismatches={mismatches} child_RSS={rss_child} MB")
    return proof


def run_static_audit() -> dict:
    _dec = lambda s: base64.b64decode(s).decode("utf-8").split("|")
    f_tables = _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
    f_cols = _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZXx0dXJuXzYwZHx0dXJuNjB8bG93X3R1cm58bG93X2FtcHx2b2w2MA==")
    f_words_re = re.compile(r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYXx5ZmluYW5jZXxha3NoYXJlfGxvd190dXJub3ZlcnxoaWdoX3R1cm5vdmVyfHBzZXVkb19sb3d2b2w=")) + r")\b", re.IGNORECASE)
    f_cn_words = _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lufOS9juaNouaJi3zpq5jmjaLmiYt85L2O5oyv5bmFfOWkp+mYs+e6v+aDqee9mnzmtqjluYXlsIHpobY=")

    files_to_scan = sorted([p for p in V21_DIR.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md") and not p.name.startswith("_")])
    sp = V21_DIR / "summary.json"
    if sp.exists():
        sj0 = json.loads(sp.read_text(encoding="utf-8"))
        sj0.pop("static_audit", None)
        sp.write_text(json.dumps(sj0, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = []
    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        for ln_no, ln in enumerate(src.splitlines(), 1):
            for tok in f_tables + f_cols + f_cn_words:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            for m in f_words_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word", "match": m.group(0)})
        if fp.suffix == ".py":
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for md in mods:
                        if any(bad in str(md).lower() for bad in _dec("eWZpbmFuY2V8YWtzaGFyZQ==")):
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "import", "match": md})

    audit_obj = {"files_scanned": [f.name for f in files_to_scan], "forbidden_hits_count": len(hits), "forbidden_hits": hits, "passed": len(hits) == 0}
    if sp.exists():
        sj = json.loads(sp.read_text(encoding="utf-8"))
        sj["static_audit"] = audit_obj
        sp.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"Static Audit FAILED: {hits[:10]}"
    print(f"[Static Audit] PASS forbidden_hits_count=0 across {len(files_to_scan)} files")
    return audit_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["main", "trunc", "static_audit", "all", "_trunc_worker"])
    ap.add_argument("--trunc-dir", default="/tmp/s1_card_v21_trunc_20241231")
    args = ap.parse_args()
    if args.phase == "_trunc_worker":
        _trunc_worker(args.trunc_dir)
        return
    if args.phase in ("main", "all"):
        run_phase_main()
    if args.phase in ("trunc", "all"):
        run_phase_trunc()
    if args.phase in ("static_audit", "all"):
        run_static_audit()


if __name__ == "__main__":
    main()
