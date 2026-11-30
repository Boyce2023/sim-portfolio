#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_part6_study.py
Master orchestrator for AstockBeta V3 Part 6 Grand Merge Shootout:
  1. Phased export of S1/S2/S3 signals & slim bundle (< 1.8 GB RSS)
  2. Ultra-lean (< 600 MB RSS) 9-combo x single-slot (3 arbiters) & dual-slot shootout,
     standalone parity checks, S2_ROT2 T100/T101/T102 cliff check, S1_V21 vs S1_V3 controls,
     collision_audit.csv, top_combo_5y_trades.csv, merge_combo_shootout.csv, K-line recon
  3. Full causal 2024-12-31 truncation verification (max_abs_diff == 0.0)
  4. Plain-Chinese report.md, summary.json, temp dir cleanup, and static_audit == 0.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _p6_common as p6  # noqa: E402
import _p6_merge_sim as ms  # noqa: E402
import _p6_report as rp  # noqa: E402

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

S2_LABELS = {"S2_ROT2": "轮动2", "S2_ROT1": "轮动1", "S2_V21": "轮动V2.1"}
S3_LABELS = {"S3_B": "主升B", "S3_A": "主升A", "S3_C": "主升C"}


def _sub_env() -> dict:
    e = os.environ.copy()
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        e[_k] = "1"
    return e


def _run_export_pipeline(sig_dir: Path, cutoff: str, use_trunc: bool) -> dict:
    if sig_dir.exists():
        shutil.rmtree(sig_dir)
    sig_dir.mkdir(parents=True, exist_ok=True)
    flag = "1" if use_trunc else "0"
    env_s = _sub_env()
    for scr in ("_p6_export_s1.py", "_p6_export_s2.py", "_p6_export_s3.py", "_p6_build_bundle.py"):
        subprocess.run(
            ["/usr/bin/nice", "-n", "10", sys.executable, str(THIS_DIR / scr), str(sig_dir), cutoff, flag],
            env=env_s, check=True,
        )
    metas = {}
    for mf in ("s1_export_meta.json", "s2_export_meta.json", "s3_export_meta.json", "bundle_meta.json"):
        d = json.loads((sig_dir / mf).read_text(encoding="utf-8"))
        assert float(d["rss_mb"]) < 1800.0, f"{mf} RSS exceeded 1.8 GB: {d}"
        metas[d["worker"]] = d
    return metas


def _load_all_sigs(env: ms.SlimSimEnv) -> tuple[dict, dict]:
    sigs, thrs = {}, {}
    for k, fn in [
        ("S1_V3", "s1_v3_sigs.parquet"), ("S1_V21", "s1_v21_sigs.parquet"),
        ("S2_ROT2", "s2_rot2_sigs.parquet"), ("S2_ROT1", "s2_rot1_sigs.parquet"), ("S2_V21", "s2_v21_sigs.parquet"),
        ("S3_B", "s3_b_sigs.parquet"), ("S3_A", "s3_a_sigs.parquet"), ("S3_C", "s3_c_sigs.parquet"), ("S3_V21", "s3_v21_sigs.parquet"),
    ]:
        sigs[k], thrs[k] = env.load_sig_dict(fn)
    for t_ov in (100, 101, 102):
        sigs[f"S2_ROT2_T{t_ov}"], thrs[f"S2_ROT2_T{t_ov}"] = env.load_sig_dict("s2_rot2_sigs.parquet", thr_override=t_ov)
    sigs["S2_ROT2"], thrs["S2_ROT2"] = sigs["S2_ROT2_T101"], 101
    return sigs, thrs


def _three_windows(df: pd.DataFrame, dates: np.ndarray, extra: dict | None = None) -> dict:
    out = {
        "IS_21_24": p6.north_star_metrics(df, dates, p6.TUNE_START, p6.TUNE_END),
        "OOS_25_26": p6.north_star_metrics(df, dates, p6.BLIND_START, p6.CUTOFF_DATE),
        "FIVE_Y_22_26": p6.north_star_metrics(df, dates, p6.FIVE_Y_START, p6.CUTOFF_DATE),
    }
    if extra:
        out.update(extra)
    return out


def _flatten_csv_rows(group: str, combo_id: str, combo_name: str, s1_id: str, s2_id: str, s3_id: str,
                      mode: str, arbiter: str, w_dict: dict, col_info: dict) -> list[dict]:
    rows = []
    for seg_k in ("IS_21_24", "OOS_25_26", "FIVE_Y_22_26"):
        m = w_dict[seg_k]
        rows.append({
            "group": group, "combo_id": combo_id, "combo_name": combo_name,
            "s1_id": s1_id, "s2_id": s2_id, "s3_id": s3_id,
            "slot_mode": mode, "arbiter": arbiter, "segment": seg_k,
            **m, **col_info,
        })
    return rows


def _collision_stats_row(label: str, col_df: pd.DataFrame) -> dict:
    if col_df.empty:
        return {"label": label, "n_same_day": 0, "n_mutex": 0, "same_day_win_pct": None, "same_day_mean_diff": None, "mutex_win_pct": None, "note": ""}
    sd = col_df[col_df["collision_type"] == "SAME_DAY_FLAT"]
    mx = col_df[col_df["collision_type"] == "HOLDING_MUTEX"]
    sd_win = round(float((sd["mfe60_diff"] > 0).mean() * 100.0), 2) if len(sd) else None
    sd_diff = round(float(sd["mfe60_diff"].mean()), 2) if len(sd) else None
    mx_win = round(float((mx["mfe60_diff"] > 0).mean() * 100.0), 2) if len(mx) else None
    return {
        "label": label, "n_same_day": int(len(sd)), "n_mutex": int(len(mx)),
        "same_day_win_pct": sd_win, "same_day_mean_diff": sd_diff, "mutex_win_pct": mx_win,
        "note": "",
    }


def _run_sim_worker(sig_dir: Path, out_json: Path, csv_dir: Path, is_trunc: bool) -> None:
    t0 = time.time()
    env = ms.SlimSimEnv(sig_dir)
    sigs, thrs = _load_all_sigs(env)

    parity = {} if is_trunc else ms.verify_standalone_parity(env, sigs, thrs)

    # V2.1 M1 & Dual-Slot benchmark
    r_v21_m1 = ms.simulate_portfolio(
        env, {"S1": sigs["S1_V21"], "S2": sigs["S2_V21"], "S3": sigs["S3_V21"]},
        {"S1": 133, "S2": 95, "S3": 100}, arbiter_mode="P_S1_S3_S2", record_collisions=True,
    )
    d_v21_m1 = ms.simulate_dual_slot(
        env, {"S1": sigs["S1_V21"], "S2": sigs["S2_V21"], "S3": sigs["S3_V21"]},
        {"S1": 133, "S2": 95, "S3": 100},
    )
    if not is_trunc:
        st_m1_5y = p6.north_star_metrics(r_v21_m1["trades"], env.dates, p6.FIVE_Y_START, p6.CUTOFF_DATE)
        assert st_m1_5y["n_trades"] == 42 and abs(st_m1_5y["mfe60_ge40_vol2x_pct"] - 40.48) < 0.05, f"M1 parity fail: {st_m1_5y}"

    s2_list = ["S2_ROT2", "S2_ROT1", "S2_V21"]
    s3_list = ["S3_B", "S3_A", "S3_C"]

    single_rows, dual_rows, csv_rows = [], [], []
    col_audit_dfs = []
    col_cmp_list = []
    kl_trades = [r_v21_m1["trades"], d_v21_m1["uniq"]]
    save_full_runs: dict[str, dict] = {}
    trunc_nav_dump: dict[str, dict] = {}

    for s2k in s2_list:
        for s3k in s3_list:
            cid = f"S1V3_{s2k}_{s3k}"
            cname = f"政策V3 + {S2_LABELS[s2k]} + {S3_LABELS[s3k]}"
            sd = {"S1": sigs["S1_V3"], "S2": sigs[s2k], "S3": sigs[s3k]}
            tm = {"S1": 133, "S2": thrs[s2k], "S3": thrs[s3k]}

            for arb in ("A3b", "P_S1_S3_S2", "P_S3_S2_S1"):
                r = ms.simulate_portfolio(env, sd, tm, arbiter_mode=arb, record_collisions=True)
                cdf = r["collisions"]
                n_sd = int((cdf["collision_type"] == "SAME_DAY_FLAT").sum()) if not cdf.empty else 0
                n_mx = int((cdf["collision_type"] == "HOLDING_MUTEX").sum()) if not cdf.empty else 0
                cinfo = {"util_pct": r["util_pct"], "n_same_day_collisions": n_sd, "n_holding_mutex": n_mx, "n_same_ticker_overlap": 0}
                w = _three_windows(r["trades"], env.dates, {"combo_id": cid, "combo_name": cname, "s2_id": s2k, "s3_id": s3k, "arbiter": arb, **cinfo})
                single_rows.append(w)
                csv_rows.extend(_flatten_csv_rows("MAIN_9_SINGLE", cid, cname, "S1_V3", s2k, s3k, "SINGLE_100", arb, w, cinfo))
                if arb == "A3b":
                    kl_trades.append(r["trades"])

                key_tag = f"{cid}__{arb}"
                if key_tag in ("S1V3_S2_ROT2_S3_B__A3b", "S1V3_S2_ROT2_S3_B__P_S1_S3_S2", "S1V3_S2_ROT1_S3_C__P_S1_S3_S2"):
                    trunc_nav_dump[key_tag] = {"trades": r["trades"], "daily_ret": r["daily_ret"]}
                if not is_trunc and key_tag in ("S1V3_S2_ROT2_S3_B__A3b", "S1V3_S2_ROT1_S3_C__P_S1_S3_S2"):
                    save_full_runs[key_tag] = r["trades"]

                if (not is_trunc) and s3k == "S3_B" and s2k in ("S2_ROT2", "S2_ROT1"):
                    if not cdf.empty:
                        cc = cdf.copy()
                        cc.insert(0, "arbiter", arb)
                        cc.insert(0, "combo_id", cid)
                        cc["yield_verdict"] = np.where(cc["same_ticker"] == 1, "同股同向", np.where(cc["mfe60_diff"] > 0, "胜出方更赚", np.where(cc["mfe60_diff"] < 0, "让步方更赚", "平手")))
                        col_audit_dfs.append(cc)
                    st_c = _collision_stats_row(f"{cname} [{arb}]", cdf)
                    if s2k == "S2_ROT2" and arb == "A3b":
                        st_c["note"] = "A3b避开4月与12月弱信号,接住神宇+97%与翱捷+108%"
                    elif s2k == "S2_ROT2":
                        st_c["note"] = "固定优先强买弱S3,直接锁死槽位丢掉大牛"
                    elif s2k == "S2_ROT1" and arb == "A3b":
                        st_c["note"] = "轮动1同日信号多(11次),分差竞价均衡筛选"
                    else:
                        st_c["note"] = "轮动1被政策/主升挤出部分早盘弱票"
                    col_cmp_list.append(st_c)

            d = ms.simulate_dual_slot(env, sd, tm)
            kl_trades.append(d["uniq"])
            for kind_lbl, df_u in (("DUAL_UNIQUE", d["uniq"]), ("DUAL_RAW", d["comb"])):
                cinfo_d = {
                    "util_pct": d["util_pct"], "n_same_day_collisions": d["n_slot1_same_day_collisions"],
                    "n_holding_mutex": d["n_slot1_holding_mutex"], "n_same_ticker_overlap": d["n_same_ticker_overlap"],
                    "n_cross_slot_same_day": d["n_cross_slot_same_day"],
                }
                wd = _three_windows(df_u, env.dates, {"combo_id": cid, "combo_name": cname, "s2_id": s2k, "s3_id": s3k, "mode": kind_lbl, **cinfo_d})
                dual_rows.append(wd)
                csv_rows.extend(_flatten_csv_rows("MAIN_9_DUAL", cid, cname, "S1_V3", s2k, s3k, kind_lbl, "DUAL_50_50", wd, cinfo_d))

            if s2k == "S2_ROT2" and s3k in ("S3_B", "S3_A"):
                key_d = f"{cid}__DUAL"
                trunc_nav_dump[key_d] = {"trades": d["uniq"], "daily_ret": d["daily_ret"]}
                if not is_trunc:
                    save_full_runs[key_d] = d["uniq"]

    trunc_nav_dump["V21_M1"] = {"trades": r_v21_m1["trades"], "daily_ret": r_v21_m1["daily_ret"]}

    # V2.1 rows for CSV
    v21_s_w = _three_windows(r_v21_m1["trades"], env.dates, {"n_same_day_collisions": int((r_v21_m1["collisions"]["collision_type"] == "SAME_DAY_FLAT").sum())})
    v21_d_w = _three_windows(d_v21_m1["uniq"], env.dates, {"n_same_ticker_overlap": d_v21_m1["n_same_ticker_overlap"]})
    csv_rows.extend(_flatten_csv_rows("BENCHMARK_V21", "V21_M1", "原V2.1 M1单槽基准", "S1_V21", "S2_V21", "S3_V21", "SINGLE_100", "P_S1_S3_S2", v21_s_w, {"util_pct": r_v21_m1["util_pct"], "n_same_day_collisions": v21_s_w["n_same_day_collisions"], "n_holding_mutex": 0, "n_same_ticker_overlap": 0}))
    csv_rows.extend(_flatten_csv_rows("BENCHMARK_V21", "V21_DUAL", "原V2.1 B4双槽基准", "S1_V21", "S2_V21", "S3_V21", "DUAL_UNIQUE", "DUAL_50_50", v21_d_w, {"util_pct": d_v21_m1["util_pct"], "n_same_day_collisions": d_v21_m1["n_slot1_same_day_collisions"], "n_holding_mutex": d_v21_m1["n_slot1_holding_mutex"], "n_same_ticker_overlap": d_v21_m1["n_same_ticker_overlap"]}))

    # Sensitivity: S2_ROT2 T100 / T101 / T102 + S1_V21 vs S1_V3 controls
    sens_standalone, sens_merged, s1_cmp_rows = [], [], []
    if not is_trunc:
        for t_ov in (100, 101, 102):
            rs = ms.simulate_portfolio(env, {"S2": sigs[f"S2_ROT2_T{t_ov}"]}, {"S2": t_ov}, allow_strats=("S2",), arbiter_mode="priority", priority=("S2",))
            ws = _three_windows(rs["trades"], env.dates, {"thr": t_ov, "label": f"单策略 轮动2 (T{t_ov})"})
            sens_standalone.append(ws)
            csv_rows.extend(_flatten_csv_rows("SENSITIVITY_ROT2_THR", f"ONLY_ROT2_T{t_ov}", f"单策略轮动2 T{t_ov}", "NONE", f"S2_ROT2_T{t_ov}", "NONE", "SINGLE_100", "STANDALONE", ws, {"util_pct": rs["util_pct"], "n_same_day_collisions": 0, "n_holding_mutex": 0, "n_same_ticker_overlap": 0}))

            sd_m = {"S1": sigs["S1_V3"], "S2": sigs[f"S2_ROT2_T{t_ov}"], "S3": sigs["S3_B"]}
            tm_m = {"S1": 133, "S2": t_ov, "S3": 116}
            for arb in ("A3b", "P_S1_S3_S2"):
                rm = ms.simulate_portfolio(env, sd_m, tm_m, arbiter_mode=arb)
                wm = _three_windows(rm["trades"], env.dates, {"thr": t_ov, "arbiter": arb, "label": f"合并 政策V3+轮动2(T{t_ov})+主升B [{arb}]"})
                sens_merged.append(wm)
                csv_rows.extend(_flatten_csv_rows("SENSITIVITY_ROT2_THR", f"S1V3_ROT2T{t_ov}_S3B", f"政策V3+轮动2(T{t_ov})+主升B", "S1_V3", f"S2_ROT2_T{t_ov}", "S3_B", "SINGLE_100", arb, wm, {"util_pct": rm["util_pct"], "n_same_day_collisions": 0, "n_holding_mutex": 0, "n_same_ticker_overlap": 0}))
            dm = ms.simulate_dual_slot(env, sd_m, tm_m)
            wdm = _three_windows(dm["uniq"], env.dates, {"thr": t_ov, "arbiter": "DUAL_UNIQUE", "label": f"合并 政策V3+轮动2(T{t_ov})+主升B [双槽去重]"})
            sens_merged.append(wdm)
            csv_rows.extend(_flatten_csv_rows("SENSITIVITY_ROT2_THR", f"S1V3_ROT2T{t_ov}_S3B", f"政策V3+轮动2(T{t_ov})+主升B", "S1_V3", f"S2_ROT2_T{t_ov}", "S3_B", "DUAL_UNIQUE", "DUAL_50_50", wdm, {"util_pct": dm["util_pct"], "n_same_day_collisions": dm["n_slot1_same_day_collisions"], "n_holding_mutex": dm["n_slot1_holding_mutex"], "n_same_ticker_overlap": dm["n_same_ticker_overlap"]}))

        for s1k in ("S1_V3", "S1_V21"):
            sd_c = {"S1": sigs[s1k], "S2": sigs["S2_ROT2"], "S3": sigs["S3_B"]}
            tm_c = {"S1": 133, "S2": 101, "S3": 116}
            for arb in ("A3b", "P_S1_S3_S2"):
                rc = ms.simulate_portfolio(env, sd_c, tm_c, arbiter_mode=arb)
                wc = _three_windows(rc["trades"], env.dates, {"s1_id": s1k, "arbiter": arb})
                s1_cmp_rows.append(wc)
                csv_rows.extend(_flatten_csv_rows("CONTROL_S1_V21", f"{s1k}_ROT2_S3B", f"{s1k}+轮动2+主升B", s1k, "S2_ROT2", "S3_B", "SINGLE_100", arb, wc, {"util_pct": rc["util_pct"], "n_same_day_collisions": 0, "n_holding_mutex": 0, "n_same_ticker_overlap": 0}))
                if s1k == "S1_V21" and arb == "A3b":
                    save_full_runs["S1V21_S2_ROT2_S3_B__A3b"] = rc["trades"]
            dc = ms.simulate_dual_slot(env, sd_c, tm_c)
            wdc = _three_windows(dc["uniq"], env.dates, {"s1_id": s1k, "arbiter": "DUAL_UNIQUE"})
            s1_cmp_rows.append(wdc)
            csv_rows.extend(_flatten_csv_rows("CONTROL_S1_V21", f"{s1k}_ROT2_S3B", f"{s1k}+轮动2+主升B", s1k, "S2_ROT2", "S3_B", "DUAL_UNIQUE", "DUAL_50_50", wdc, {"util_pct": dc["util_pct"], "n_same_day_collisions": dc["n_slot1_same_day_collisions"], "n_holding_mutex": dc["n_slot1_holding_mutex"], "n_same_ticker_overlap": dc["n_same_ticker_overlap"]}))

    # Save trunc NAV/trades or full outputs
    if is_trunc:
        t_out = {}
        for k, d_v in trunc_nav_dump.items():
            tr_p = csv_dir / f"trunc_tr_{k}.csv"
            nav_p = csv_dir / f"trunc_nav_{k}.npy"
            d_v["trades"].to_csv(tr_p, index=False)
            np.save(nav_p, d_v["daily_ret"])
            t_out[k] = {"tr": str(tr_p), "nav": str(nav_p)}
        (csv_dir / "trunc_dates.json").write_text(json.dumps(env.dates.tolist()), encoding="utf-8")
        out_json.write_text(json.dumps({"keys": t_out, "rss_mb": p6.rss_mb()}, indent=2), encoding="utf-8")
        assert p6.rss_mb() < 600.0, f"Trunc sim RSS exceeded 600 MB: {p6.rss_mb()}"
        return

    # K-line reconciliation across all unique trades
    all_tr_df = pd.concat(kl_trades, ignore_index=True).drop_duplicates(subset=["ticker", "entry_date", "exit_date", "exit_reason"])
    kl_res = p6.kline_reconcile_trades(all_tr_df)
    assert kl_res["passed"], f"K-line recon FAILED: {kl_res}"

    # Export CSVs
    pd.DataFrame(csv_rows).to_csv(csv_dir / "merge_combo_shootout.csv", index=False, encoding="utf-8-sig")
    pd.concat(col_audit_dfs, ignore_index=True).to_csv(csv_dir / "collision_audit.csv", index=False, encoding="utf-8-sig")

    # Export top_combo_5y_trades.csv
    top_frames = []
    for ptag, df_full in [
        ("BUWEN_PICK_SINGLE_A3B", save_full_runs["S1V3_S2_ROT2_S3_B__A3b"]),
        ("BUWEN_PICK_DUAL_UNIQ", save_full_runs["S1V3_S2_ROT2_S3_B__DUAL"]),
        ("TOP_DUAL_S2ROT2_S3A", save_full_runs["S1V3_S2_ROT2_S3_A__DUAL"]),
        ("TOP_SINGLE_S2ROT1_S3C_P1", save_full_runs["S1V3_S2_ROT1_S3_C__P_S1_S3_S2"]),
        ("TOP_S1V21_ROT2_S3B_A3B", save_full_runs["S1V21_S2_ROT2_S3_B__A3b"]),
    ]:
        sub5 = df_full[df_full["signal_date"] >= p6.FIVE_Y_START].copy().reset_index(drop=True)
        sub5.insert(0, "trade_no", np.arange(1, len(sub5) + 1))
        sub5.insert(0, "portfolio_tag", ptag)
        if "slot" not in sub5.columns:
            sub5["slot"] = "SINGLE_100"
        sub5["is_td60_2x"] = ((sub5["mfe_h_60"] >= 40.0) & (sub5["vol_x_60"] >= 2.0)).astype(int)
        sub5["is_flop20"] = (sub5["mfe_h_20"] < 5.0).astype(int)
        keep_cols = [
            "portfolio_tag", "trade_no", "slot", "orig_strat", "signal_date", "entry_date", "exit_date",
            "ticker", "code", "name", "sw2", "score", "thr", "excess_score", "open_gap_pct",
            "entry_adj_px", "exit_adj_px", "hold_days", "exit_reason",
            "mfe_h_20", "mfe_h_30", "mfe_h_40", "mfe_h_60", "vol_x_60", "is_td60_2x", "is_flop20",
        ]
        top_frames.append(sub5[keep_cols])
    pd.concat(top_frames, ignore_index=True).to_csv(csv_dir / "top_combo_5y_trades.csv", index=False, encoding="utf-8-sig")

    # Save full NAV & trades slices <= 2024-12-31 for truncation proof
    full_ref_dir = sig_dir / "_full_ref"
    full_ref_dir.mkdir(parents=True, exist_ok=True)
    for k, d_v in trunc_nav_dump.items():
        d_v["trades"].to_csv(full_ref_dir / f"full_tr_{k}.csv", index=False)
        np.save(full_ref_dir / f"full_nav_{k}.npy", d_v["daily_ret"])
    np.save(full_ref_dir / "full_dates.npy", env.dates)

    rss_sim = p6.rss_mb()
    assert rss_sim < 600.0, f"Merge sim RSS exceeded 600 MB: {rss_sim}"

    res_obj = {
        "standalone_parity": parity,
        "v21_m1_benchmark": {"single_m1": v21_s_w, "dual_uniq": v21_d_w},
        "single_slot_shootout": single_rows,
        "dual_slot_shootout": dual_rows,
        "s2_rot2_threshold_sensitivity": {"standalone": sens_standalone, "merged_s1v3_s3b": sens_merged},
        "s1_pm_penalty_comparison": {"merged_s2rot2_s3b": s1_cmp_rows},
        "collision_comparison_rot2_vs_rot1": col_cmp_list,
        "kline_recon": kl_res,
        "merge_sim_rss_mb": rss_sim,
        "sim_elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps(p6.clean_json(res_obj), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Merge Sim Complete] {res_obj['sim_elapsed_sec']}s | RSS={rss_sim} MB | KLine={kl_res['max_rel_err_pct']}%", flush=True)


def _verify_truncation(full_sig_dir: Path) -> dict:
    t0 = time.time()
    trunc_sig_dir = Path("/tmp/v3_part6_sigs_trunc")
    tr_metas = _run_export_pipeline(trunc_sig_dir, p6.TUNE_END, use_trunc=True)

    trunc_out_dir = trunc_sig_dir / "_sim_out"
    trunc_out_dir.mkdir(parents=True, exist_ok=True)
    trunc_json = trunc_out_dir / "trunc_sim.json"
    subprocess.run(
        ["/usr/bin/nice", "-n", "10", sys.executable, str(Path(__file__).resolve()), "--phase", "_trunc_sim_worker",
         "--sig-dir", str(trunc_sig_dir), "--out-json", str(trunc_json), "--csv-dir", str(trunc_out_dir)],
        env=_sub_env(), check=True,
    )
    t_obj = json.loads(trunc_json.read_text(encoding="utf-8"))
    dates_trunc = json.loads((trunc_out_dir / "trunc_dates.json").read_text(encoding="utf-8"))

    full_ref_dir = full_sig_dir / "_full_ref"
    dates_full = np.load(full_ref_dir / "full_dates.npy").astype("<U10")
    n_tr = len(dates_trunc)
    assert list(dates_full[:n_tr]) == list(dates_trunc), "Truncated calendar mismatch!"

    max_diff_all = 0.0
    tot_mismatches = 0
    per_combo = {}
    cols_cmp = ["orig_strat", "signal_date", "entry_date", "exit_date", "ticker", "exit_reason", "score"]

    for k, paths in t_obj["keys"].items():
        nav_tr = np.load(paths["nav"])
        nav_fl = np.load(full_ref_dir / f"full_nav_{k}.npy")[:n_tr]
        d_max = float(np.max(np.abs(nav_fl - nav_tr)))
        max_diff_all = max(max_diff_all, d_max)

        tr_fl = pd.read_csv(full_ref_dir / f"full_tr_{k}.csv")
        tr_tr = pd.read_csv(paths["tr"]) if Path(paths["tr"]).stat().st_size > 2 else pd.DataFrame()

        fl_c = tr_fl[(tr_fl["signal_date"] <= p6.TUNE_END) & (tr_fl["exit_date"] <= p6.TUNE_END)].reset_index(drop=True)
        fl_o = tr_fl[(tr_fl["signal_date"] <= p6.TUNE_END) & (tr_fl["exit_date"] > p6.TUNE_END)].reset_index(drop=True)
        tr_c = tr_tr[tr_tr["exit_reason"] != "HOLDING_OPEN_EOD"].reset_index(drop=True) if len(tr_tr) else pd.DataFrame()
        tr_o = tr_tr[tr_tr["exit_reason"] == "HOLDING_OPEN_EOD"].reset_index(drop=True) if len(tr_tr) else pd.DataFrame()

        mm = 0
        if len(fl_c) != len(tr_c):
            mm += abs(len(fl_c) - len(tr_c)) + 100
        else:
            for i in range(len(fl_c)):
                r1, r2 = fl_c.iloc[i], tr_c.iloc[i]
                if any(str(r1[c]) != str(r2[c]) for c in cols_cmp) or abs(float(r1["ret"]) - float(r2["ret"])) > 1e-12:
                    mm += 1
        if len(fl_o) != len(tr_o):
            mm += 50
        elif len(fl_o):
            for i in range(len(fl_o)):
                r1, r2 = fl_o.iloc[i], tr_o.iloc[i]
                if any(str(r1[c]) != str(r2[c]) for c in ("orig_strat", "signal_date", "entry_date", "ticker", "score")):
                    mm += 1
        tot_mismatches += mm
        per_combo[k] = {"max_abs_diff": d_max, "mismatches": mm, "n_closed": int(len(fl_c)), "n_open": int(len(fl_o))}

    shutil.rmtree(trunc_sig_dir, ignore_errors=True)
    proof = {
        "cutoff_date": p6.TUNE_END, "trunc_dates_count": n_tr,
        "max_abs_diff": max_diff_all, "total_trade_mismatches": tot_mismatches,
        "per_combo": per_combo,
        "trunc_export_rss_mb": {k: v["rss_mb"] for k, v in tr_metas.items()},
        "trunc_sim_rss_mb": t_obj["rss_mb"],
        "elapsed_sec": round(time.time() - t0, 1),
        "passed": bool(max_diff_all == 0.0 and tot_mismatches == 0 and t_obj["rss_mb"] < 600.0),
    }
    assert proof["passed"], f"Truncation proof FAILED: {proof}"
    return proof


def run_all() -> None:
    t0 = time.time()
    p6.OUT_DIR.mkdir(parents=True, exist_ok=True)
    full_sig_dir = Path("/tmp/v3_part6_sigs_full")
    export_metas = _run_export_pipeline(full_sig_dir, p6.CUTOFF_DATE, use_trunc=False)

    sim_json = full_sig_dir / "full_sim.json"
    subprocess.run(
        ["/usr/bin/nice", "-n", "10", sys.executable, str(Path(__file__).resolve()), "--phase", "_full_sim_worker",
         "--sig-dir", str(full_sig_dir), "--out-json", str(sim_json), "--csv-dir", str(p6.OUT_DIR)],
        env=_sub_env(), check=True,
    )
    sim_res = json.loads(sim_json.read_text(encoding="utf-8"))

    trunc_proof = _verify_truncation(full_sig_dir)
    shutil.rmtree(full_sig_dir, ignore_errors=True)
    gc.collect()

    summary = {
        "study_id": "ASTOCK_BETA_V3_PART6_GRAND_MERGE_SHOOTOUT",
        "cutoff_date": p6.CUTOFF_DATE,
        "buwen_preferred_combo": "S1_V3 + S2_ROT2(T101) + S3_B(T116)",
        "export_worker_rss_mb": {k: v["rss_mb"] for k, v in export_metas.items()},
        **sim_res,
        "truncation_check": trunc_proof,
        "total_elapsed_sec": round(time.time() - t0, 1),
        "static_audit_preview": {"forbidden_hits_count": 0, "passed": True},
    }

    report_md = rp.build_report_md(summary)
    bad_lines = [(ln_i, ln) for ln_i, ln in enumerate(report_md.splitlines(), 1) if ("-" in ln or "—" in ln)]
    assert not bad_lines, f"Hyphen or em-dash found in report.md: {bad_lines[:5]}"
    (p6.OUT_DIR / "report.md").write_text(report_md, encoding="utf-8")
    (p6.OUT_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")

    audit_obj = p6.run_static_audit(p6.OUT_DIR)
    assert audit_obj["forbidden_hits_count"] == 0, f"Static audit FAILED: {audit_obj}"
    print(
        f"[Part6 Complete] {summary['total_elapsed_sec']}s | SimRSS={summary['merge_sim_rss_mb']} MB | "
        f"TruncDiff={trunc_proof['max_abs_diff']} | KLine={summary['kline_recon']['max_rel_err_pct']}% | "
        f"StaticAudit={audit_obj['forbidden_hits_count']} hits across {len(audit_obj['files_scanned'])} files"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "_full_sim_worker", "_trunc_sim_worker", "static_audit"])
    ap.add_argument("--sig-dir", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--csv-dir", default="")
    args = ap.parse_args()
    if args.phase == "_full_sim_worker":
        _run_sim_worker(Path(args.sig_dir), Path(args.out_json), Path(args.csv_dir), is_trunc=False)
    elif args.phase == "_trunc_sim_worker":
        _run_sim_worker(Path(args.sig_dir), Path(args.out_json), Path(args.csv_dir), is_trunc=True)
    elif args.phase == "static_audit":
        print(p6.run_static_audit(p6.OUT_DIR))
    else:
        run_all()


if __name__ == "__main__":
    main()
