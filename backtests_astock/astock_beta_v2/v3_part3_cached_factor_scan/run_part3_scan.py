#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_part3_scan.py
V3 Part 3 master orchestrator for A-share Beta V2.1 cached clean-factor incremental scan.
Sequentially executes S1 -> S2 -> S3 in isolated low-priority subprocesses (< 1.8 GB RSS),
verifies physical 2024-12-31 cache truncation consistency (max_abs_diff == 0.0),
exports all CSV deliverables, summary.json, initial report.md, and runs static audit.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import datetime as dt
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _audit_and_catalog import (  # noqa: E402
    build_alignment_map,
    load_aligned_rows,
    rss_mb,
    run_static_audit,
)
from _scan_worker import compute_day_pct_tails  # noqa: E402
from _strat_adapters import CACHE_NF_TRUNC, StrategyAdapter  # noqa: E402

PY_BIN = "/opt/homebrew/bin/python3.13"
TUNE_END = "2024-12-31"
TMP_ROOT = Path("/tmp")


def _child_env() -> dict[str, str]:
    sub_env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        sub_env[k] = "1"
    sub_env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return sub_env


def _run_child(cmd: list[str], label: str) -> None:
    print(f"[MASTER] launching {label}...", flush=True)
    proc = subprocess.run(
        cmd,
        env=_child_env(),
        preexec_fn=lambda: os.nice(10),
        capture_output=True,
        text=True,
    )
    if proc.stdout:
        print(proc.stdout.strip(), flush=True)
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr.strip(), file=sys.stderr, flush=True)
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


def _pick_trunc_test_item(scan_json: Path) -> dict | None:
    scan_data = json.loads(scan_json.read_text(encoding="utf-8"))
    for bucket in (scan_data["locked_penalty"], scan_data["locked_bonus"], scan_data["locked_short"]):
        if bucket:
            it = bucket[0]
            wt = int(it.get("locked_weight", it.get("short_locked_weight", 0)))
            return {
                "factor_id": it["factor_id"],
                "source_cache": it["source_cache"],
                "tail_dir": it["tail_dir"],
                "weight": wt,
                "file_path": next(
                    r["file_path"] for r in scan_data["stage_b_all_50"] if r["factor_id"] == it["factor_id"]
                ),
            }
    for it in scan_data["stage_b_all_50"]:
        if int(it.get("is_21_24_n_diff_vs_base", 0)) > 0:
            return {
                "factor_id": it["factor_id"],
                "source_cache": it["source_cache"],
                "tail_dir": it["tail_dir"],
                "weight": int(it["locked_weight"]),
                "file_path": it["file_path"],
            }
    return None


def run_trunc_side(strategy: str, mode: str, scan_json: Path, trunc_dir: Path, out_npz: Path, out_meta: Path) -> None:
    """Run either 'trunc' (<=2024-12-31 physical cache) or 'full' (<=2026 capped at 2024-12-31) in isolation (<1.8 GB)."""
    test_item = _pick_trunc_test_item(scan_json)
    if mode == "trunc":
        if trunc_dir.exists():
            shutil.rmtree(trunc_dir, ignore_errors=True)
        trunc_dir.mkdir(parents=True, exist_ok=True)
        ad = StrategyAdapter(strategy, cutoff_date=TUNE_END, nf_dir=CACHE_NF_TRUNC, trunc_tmp=trunc_dir)
        end_idx = ad.T - 1
    else:
        ad = StrategyAdapter(strategy, cutoff_date="2026-11-27")
        end_idx = int(np.searchsorted(ad.dates, TUNE_END, side="right")) - 1

    assert str(ad.dates[end_idx]) == TUNE_END, f"End date mismatch: {ad.dates[end_idx]}"
    tr_b, nav_b = ad.simulate(None, {}, end_idx, ad.base_max_hold, mfe_end_idx=end_idx, collect_nav=True)

    tr_f, nav_f = pd.DataFrame(), np.zeros(0, dtype=np.float64)
    if test_item is not None:
        al = build_alignment_map(ad.dates, ad.tickers)
        sl, fl_ts, fl_j = ad.build_cand_index_map(end_idx)
        act = ad.active_ts_all[ad.active_ts_all < end_idx]
        t2r = {int(ts): r for r, ts in enumerate(act)}
        fl_r = np.array([t2r[int(ts)] for ts in fl_ts], dtype=np.int32)
        rp = ad.mfe.build_rank_pool(act, ad.tickers)
        rp[fl_r, fl_j] = True
        mat = load_aligned_rows(test_item["file_path"], al[test_item["source_cache"]], act)
        hi, lo = compute_day_pct_tails(mat, rp)
        del mat
        m_1d = (hi if test_item["tail_dir"] == "HIGH" else lo)[fl_r, fl_j]
        del hi, lo, rp
        delta = m_1d.astype(np.int16) * int(test_item["weight"])
        tr_f, nav_f = ad.simulate(delta, sl, end_idx, ad.base_max_hold, mfe_end_idx=end_idx, collect_nav=True)

    ad.close()
    peak_rss = rss_mb()
    assert peak_rss < 1800.0, f"{strategy} {mode} trunc RSS breach: {peak_rss}"

    cols = ["signal_date", "entry_date", "exit_date", "ticker", "score", "ret_pct"]
    np.savez(out_npz, nav_b=nav_b, nav_f=nav_f)
    meta = {
        "strategy": strategy,
        "mode": mode,
        "end_idx": int(end_idx),
        "end_date": str(ad.dates[end_idx]),
        "peak_rss_mb": peak_rss,
        "tested_factor": test_item["factor_id"] if test_item else None,
        "tested_tail": test_item["tail_dir"] if test_item else None,
        "tested_weight": test_item["weight"] if test_item else None,
        "trades_b": tr_b[cols].to_dict("records") if not tr_b.empty else [],
        "trades_f": tr_f[cols].to_dict("records") if not tr_f.empty else [],
    }
    out_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    if mode == "trunc":
        shutil.rmtree(trunc_dir, ignore_errors=True)
    print(f"[TRUNC {strategy} {mode}] end={end_idx} ({meta['end_date']}) RSS={peak_rss}MB", flush=True)


def _compare_trunc_sides(strategy: str, npz_t: Path, meta_t: Path, npz_f: Path, meta_f: Path) -> dict:
    mt = json.loads(meta_t.read_text(encoding="utf-8"))
    mf = json.loads(meta_f.read_text(encoding="utf-8"))
    assert mt["end_idx"] == mf["end_idx"] and mt["end_date"] == mf["end_date"] == TUNE_END
    dt_arr = np.load(npz_t)
    df_arr = np.load(npz_f)
    base_nav_diff = float(np.max(np.abs(dt_arr["nav_b"] - df_arr["nav_b"])))
    fac_nav_diff = float(np.max(np.abs(dt_arr["nav_f"] - df_arr["nav_f"]))) if len(dt_arr["nav_f"]) else 0.0
    base_tr_diff = 0 if mt["trades_b"] == mf["trades_b"] else max(1, abs(len(mt["trades_b"]) - len(mf["trades_b"])))
    fac_tr_diff = 0 if mt["trades_f"] == mf["trades_f"] else max(1, abs(len(mt["trades_f"]) - len(mf["trades_f"])))
    max_diff = max(base_nav_diff, fac_nav_diff)
    tot_tr_diff = int(base_tr_diff + fac_tr_diff)
    peak_rss = max(float(mt["peak_rss_mb"]), float(mf["peak_rss_mb"]))
    assert max_diff == 0.0, f"{strategy} trunc nav diff: {max_diff}"
    assert tot_tr_diff == 0, f"{strategy} trunc trade diff: {tot_tr_diff}"
    assert peak_rss < 1800.0, f"{strategy} trunc RSS breach: {peak_rss}"
    print(
        f"[TRUNC CHECK {strategy}] max_abs_diff={max_diff:.1f} trade_diff={tot_tr_diff} "
        f"(factor={mt['tested_factor']}) max_RSS={peak_rss}MB",
        flush=True,
    )
    return {
        "strategy": strategy,
        "trunc_cutoff": TUNE_END,
        "base_nav_max_abs_diff": base_nav_diff,
        "base_trade_mismatches": int(base_tr_diff),
        "base_trades_cnt_is": len(mt["trades_b"]),
        "tested_factor": mt["tested_factor"],
        "tested_tail": mt["tested_tail"],
        "tested_weight": mt["tested_weight"],
        "factor_nav_max_abs_diff": fac_nav_diff,
        "factor_trade_mismatches": int(fac_tr_diff),
        "factor_trades_cnt_is": len(mt["trades_f"]),
        "max_abs_diff": max_diff,
        "trade_mismatches": tot_tr_diff,
        "peak_rss_mb": peak_rss,
        "passed": True,
    }


def _export_strategy_csv(scan_data: dict, out_csv: Path) -> None:
    st = scan_data["strategy"]
    rows: list[dict] = []

    base_row = {
        "strategy": st,
        "row_type": "BASELINE",
        "role": "BASELINE",
        "factor_id": f"{st}_V21_BASE",
        "source_cache": "V21_LOCKED",
        "family_id": "BASELINE",
        "cn_desc": f"{st}现行V2.1锁定基线(持有上限{scan_data['base_max_hold']}日)",
        "tail_dir": "NONE",
        "locked_weight": 0,
        "stage_b_pass_is": True,
        "stage_b_score": 0.0,
        "is_win_win_count_rate": False,
        "stage_c_entered": True,
        "oos_survived": True,
        "oos_status": "BASELINE",
        "five_y_win_win_count_rate": False,
    }
    for wk in ("is_21_24", "oos_25_26", "five_y_22_26"):
        for mk, mv in scan_data["baseline_std"][wk].items():
            base_row[f"{wk}_{mk}"] = mv
    rows.append(base_row)

    # Map Stage C enriched entries onto stage_b_all_50
    c_lookup = {(r["role"], r["factor_id"], r["tail_dir"]): r for r in scan_data["locked_bonus"] + scan_data["locked_penalty"]}
    for item in scan_data["stage_b_all_50"]:
        key = (item["role"], item["factor_id"], item["tail_dir"])
        src = c_lookup.get(key, item)
        rec = {
            "strategy": st,
            "row_type": "LOCKED_STAGE_C" if src.get("stage_c_entered") else "STAGE_B_CAND",
            "role": src["role"],
            "factor_id": src["factor_id"],
            "source_cache": src["source_cache"],
            "family_id": src["family_id"],
            "cn_desc": src["cn_desc"],
            "tail_dir": src["tail_dir"],
            "locked_weight": src["locked_weight"],
            "stage_b_pass_is": src["stage_b_pass_is"],
            "stage_b_score": src["stage_b_score"],
            "is_win_win_count_rate": src["is_win_win_count_rate"],
            "w6_is_n": src["w6_is_n"],
            "w6_is_td60_2x": src["w6_is_td60_2x"],
            "w6_is_fake": src["w6_is_fake"],
            "w6_is_flop20": src["w6_is_flop20"],
            "w10_is_n": src["w10_is_n"],
            "w10_is_td60_2x": src["w10_is_td60_2x"],
            "w10_is_fake": src["w10_is_fake"],
            "w10_is_flop20": src["w10_is_flop20"],
            "stage_c_entered": bool(src.get("stage_c_entered", False)),
            "oos_survived": src.get("oos_survived", ""),
            "oos_status": src.get("oos_status", "NOT_LOCKED"),
            "five_y_win_win_count_rate": src.get("five_y_win_win_count_rate", ""),
        }
        for k, v in src.items():
            if k.startswith(("is_21_24_", "oos_25_26_", "five_y_22_26_")):
                rec[k] = v
        rows.append(rec)

    if scan_data["locked_combo"] is not None:
        cb = scan_data["locked_combo"]
        cb_row = {
            "strategy": st,
            "row_type": "LOCKED_COMBO",
            "role": "COMBO",
            "factor_id": cb["factor_id"],
            "source_cache": "MULTI",
            "family_id": "ORTHO_COMBO",
            "cn_desc": f"{cb['bonus_desc']} + {cb['penalty_desc']}",
            "tail_dir": f"{cb['bonus_tail']}+{cb['penalty_tail']}",
            "locked_weight": f"{cb['bonus_weight']:+d}/{cb['penalty_weight']:+d}",
            "stage_b_pass_is": True,
            "stage_b_score": "",
            "is_win_win_count_rate": "",
            "stage_c_entered": True,
            "oos_survived": cb["oos_survived"],
            "oos_status": cb["oos_status"],
        }
        for wk in ("is_21_24", "oos_25_26", "five_y_22_26"):
            for mk, mv in cb[wk].items():
                cb_row[f"{wk}_{mk}"] = mv
        rows.append(cb_row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")


def _export_short_csv(all_scans: list[dict], out_csv: Path) -> None:
    rows: list[dict] = []
    for scan_data in all_scans:
        st = scan_data["strategy"]
        hz = scan_data["short_max_hold"]
        b_row = {
            "strategy": st,
            "horizon_days": hz,
            "row_type": "BASELINE_SHORT",
            "role": "BASELINE",
            "factor_id": f"{st}_V21_SHORT_{hz}D",
            "source_cache": "V21_LOCKED",
            "cn_desc": f"{st}短周期({hz}日持有上限)V2.1基线",
            "tail_dir": "NONE",
            "short_locked_weight": 0,
            "short_pass_is": True,
            "short_oos_survived": True,
            "short_oos_status": "BASELINE",
        }
        for wk in ("is_21_24", "oos_25_26", "five_y_22_26"):
            for mk, mv in scan_data["baseline_short"][wk].items():
                b_row[f"{wk}_{mk}"] = mv
        rows.append(b_row)

        seen_keys = set()
        for r in scan_data["locked_short"]:
            rec = dict(r)
            rec["row_type"] = "LOCKED_SHORT_STAGE_C"
            rows.append(rec)
            seen_keys.add((r["role"], r["factor_id"], r["tail_dir"]))

        # Include top Stage B short candidates for cross-reference in the CSV
        cands = sorted(scan_data["stage_b_all_50"], key=lambda x: x["short_score_is"], reverse=True)
        added = 0
        for c in cands:
            k = (c["role"], c["factor_id"], c["tail_dir"])
            if k in seen_keys:
                continue
            seen_keys.add(k)
            rec = {
                "strategy": st,
                "horizon_days": hz,
                "row_type": "STAGE_B_SHORT_CAND",
                "role": c["role"],
                "factor_id": c["factor_id"],
                "source_cache": c["source_cache"],
                "cn_desc": c["cn_desc"],
                "tail_dir": c["tail_dir"],
                "short_locked_weight": c["short_locked_weight"],
                "short_pass_is": c["short_pass_is"],
                "short_oos_survived": "",
                "short_oos_status": "NOT_LOCKED",
            }
            for k_f, v_f in c.items():
                if k_f.startswith("short_is_"):
                    rec["is_21_24_" + k_f[len("short_is_"):]] = v_f
            rows.append(rec)
            added += 1
            if added >= 10:
                break

    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")


def _near_miss_highlights(scan_data: dict) -> list[dict]:
    """Summarize top non-locked candidates in 21-24 that changed trades for diagnostic context."""
    out = []
    for role in ("BONUS", "PENALTY"):
        pool = [
            r for r in scan_data["stage_b_all_50"]
            if r["role"] == role and not r["stage_b_pass_is"] and r["is_21_24_n_diff_vs_base"] > 0
        ]
        pool.sort(key=lambda x: x["stage_b_score"], reverse=True)
        for r in pool[:3]:
            out.append({
                "role": role,
                "factor_id": r["factor_id"],
                "tail_dir": r["tail_dir"],
                "cn_desc": r["cn_desc"],
                "w6": {"n": r["w6_is_n"], "td60_2x_pct": r["w6_is_td60_2x"], "fake_pct": r["w6_is_fake"], "flop20_pct": r["w6_is_flop20"]},
                "w10": {"n": r["w10_is_n"], "td60_2x_pct": r["w10_is_td60_2x"], "fake_pct": r["w10_is_fake"], "flop20_pct": r["w10_is_flop20"]},
            })
    return out


def build_summary_and_draft_report(scans: list[dict], truncs: list[dict]) -> dict:
    tot_scanned = scans[0]["n_clean_factors_scanned"]
    tot_is_locked = sum(s["stage_b_locked_bonus_cnt"] + s["stage_b_locked_penalty_cnt"] for s in scans)
    tot_oos_surv = sum(s["stage_c_survived_cnt"] for s in scans)
    tot_zero_diff = sum(s["stage_c_zero_oos_diff_cnt"] for s in scans)
    tot_win_win_is = sum(sum(1 for r in s["stage_b_all_50"] if r["is_win_win_count_rate"] and r["stage_b_pass_is"]) for s in scans)
    tot_win_win_5y = sum(sum(1 for r in s["locked_bonus"] + s["locked_penalty"] if r.get("five_y_win_win_count_rate")) for s in scans)
    tot_sh_locked = sum(s["stage_b_locked_short_cnt"] for s in scans)
    tot_sh_surv = sum(sum(1 for r in s["locked_short"] if r["short_oos_survived"]) for s in scans)

    per_strat = {}
    rss_map = {}
    for s in scans:
        st = s["strategy"]
        rss_map[f"scan_{st}"] = s["peak_rss_mb"]
        per_strat[st] = {
            "base_max_hold": s["base_max_hold"],
            "short_max_hold": s["short_max_hold"],
            "n_clean_factors_scanned": s["n_clean_factors_scanned"],
            "n_active_days_is": s["n_active_days_is"],
            "n_boundary_obs_is": s["n_boundary_obs_is"],
            "stage_a_bonus_top25_cnt": s["stage_a_bonus_top25_cnt"],
            "stage_a_penalty_top25_cnt": s["stage_a_penalty_top25_cnt"],
            "stage_b_locked_bonus_cnt": s["stage_b_locked_bonus_cnt"],
            "stage_b_locked_penalty_cnt": s["stage_b_locked_penalty_cnt"],
            "stage_b_locked_short_cnt": s["stage_b_locked_short_cnt"],
            "stage_c_survived_cnt": s["stage_c_survived_cnt"],
            "stage_c_zero_oos_diff_cnt": s["stage_c_zero_oos_diff_cnt"],
            "oos_attrition_pct": s["oos_attrition_pct"],
            "baseline_std": s["baseline_std"],
            "baseline_short": s["baseline_short"],
            "locked_bonus": s["locked_bonus"],
            "locked_penalty": s["locked_penalty"],
            "locked_short": s["locked_short"],
            "locked_combo": s["locked_combo"],
            "near_miss_highlights": _near_miss_highlights(s),
            "timings_sec": s["timings_sec"],
            "peak_rss_mb": s["peak_rss_mb"],
        }

    for tr in truncs:
        rss_map[f"trunc_{tr['strategy']}"] = tr["peak_rss_mb"]

    summary = {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "output_dir": str(OUT_DIR),
        "total_clean_factors_scanned": tot_scanned,
        "overall_findings": {
            "stage_b_screened_std_total": int(tot_is_locked),
            "stage_c_oos_survived_std_total": int(tot_oos_surv),
            "stage_c_zero_oos_diff_total": int(tot_zero_diff),
            "overall_std_oos_attrition_pct": round((1.0 - tot_oos_surv / max(tot_is_locked, 1)) * 100.0, 1) if tot_is_locked else None,
            "stage_b_locked_short_total": int(tot_sh_locked),
            "stage_c_oos_survived_short_total": int(tot_sh_surv),
            "win_win_more_trades_and_higher_rate_is": int(tot_win_win_is),
            "win_win_more_trades_and_higher_rate_5y": int(tot_win_win_5y),
        },
        "truncation_check": {
            "cutoff_date": TUNE_END,
            "all_passed": all(t["passed"] and t["max_abs_diff"] == 0.0 and t["trade_mismatches"] == 0 for t in truncs),
            "max_abs_diff": max(t["max_abs_diff"] for t in truncs),
            "total_trade_mismatches": sum(t["trade_mismatches"] for t in truncs),
            "per_strategy": {t["strategy"]: t for t in truncs},
        },
        "peak_rss_mb_by_process": rss_map,
        "max_peak_rss_mb": max(rss_map.values()),
        "per_strategy": per_strat,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    t_all = time.time()
    scan_paths = {}
    trunc_paths = {}
    for st in ("S1", "S2", "S3"):
        out_p = TMP_ROOT / f"v3p3_{st.lower()}.json"
        _run_child(
            [PY_BIN, str(OUT_DIR / "_scan_worker.py"), "--strategy", st, "--out-json", str(out_p)],
            f"scan_{st}",
        )
        scan_paths[st] = out_p

    truncs = []
    for st in ("S1", "S2", "S3"):
        st_l = st.lower()
        t_dir = TMP_ROOT / f"v3p3_trunc_cache_{st_l}"
        npz_t, meta_t = TMP_ROOT / f"v3p3_tside_{st_l}_t.npz", TMP_ROOT / f"v3p3_tside_{st_l}_t.json"
        npz_f, meta_f = TMP_ROOT / f"v3p3_tside_{st_l}_f.npz", TMP_ROOT / f"v3p3_tside_{st_l}_f.json"
        _run_child(
            [
                PY_BIN, str(OUT_DIR / "run_part3_scan.py"),
                "--phase", "_trunc_side", "--mode", "trunc", "--strategy", st,
                "--scan-json", str(scan_paths[st]), "--trunc-dir", str(t_dir),
                "--out-npz", str(npz_t), "--out-json", str(meta_t),
            ],
            f"trunc_{st}_trunc",
        )
        _run_child(
            [
                PY_BIN, str(OUT_DIR / "run_part3_scan.py"),
                "--phase", "_trunc_side", "--mode", "full", "--strategy", st,
                "--scan-json", str(scan_paths[st]), "--trunc-dir", str(t_dir),
                "--out-npz", str(npz_f), "--out-json", str(meta_f),
            ],
            f"trunc_{st}_full",
        )
        truncs.append(_compare_trunc_sides(st, npz_t, meta_t, npz_f, meta_f))

    scans = [json.loads(scan_paths[st].read_text(encoding="utf-8")) for st in ("S1", "S2", "S3")]

    for s in scans:
        _export_strategy_csv(s, OUT_DIR / f"{s['strategy'].lower()}_scan_results.csv")
    _export_short_csv(scans, OUT_DIR / "short_horizon_anti_fakedragon.csv")

    summary = build_summary_and_draft_report(scans, truncs)
    sa = run_static_audit(OUT_DIR)
    print(
        f"[MASTER DONE] total={time.time() - t_all:.1f}s | max_rss={summary['max_peak_rss_mb']}MB | "
        f"trunc_diff={summary['truncation_check']['max_abs_diff']} | "
        f"static_audit_hits={sa['forbidden_hits_count']}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="master", choices=["master", "_trunc_side"])
    ap.add_argument("--mode", default="trunc", choices=["trunc", "full"])
    ap.add_argument("--strategy", default="S1", choices=["S1", "S2", "S3"])
    ap.add_argument("--scan-json", default="")
    ap.add_argument("--trunc-dir", default="")
    ap.add_argument("--out-npz", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    if args.phase == "_trunc_side":
        run_trunc_side(
            args.strategy, args.mode, Path(args.scan_json),
            Path(args.trunc_dir), Path(args.out_npz), Path(args.out_json),
        )
    else:
        main()
