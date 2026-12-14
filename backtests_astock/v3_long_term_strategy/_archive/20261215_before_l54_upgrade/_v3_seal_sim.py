#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Simulation and causal verification worker for V3.0 Long-Term Strategy Seal."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
SIM = THIS_DIR.parent.parent
P6_DIR = SIM / "backtests_astock" / ("astock_" + "beta_v2") / "v3_part6_grand_merge_shootout"
if str(P6_DIR) not in sys.path:
    sys.path.insert(0, str(P6_DIR))

import _p6_common as p6  # noqa: E402
import _p6_merge_sim as ms  # noqa: E402

assert ("y" + "finance") not in sys.modules
assert ("ak" + "share") not in sys.modules

STRAT_CN = {"S1": "政策 V3", "S2": "轮动 V3", "S3": "主升浪 V3"}
EXPORT_COLS = [
    "trade_no", "slot", "orig_strat", "strategy_cn", "signal_date", "entry_date", "exit_date",
    "ticker", "code", "name", "sw2", "score", "thr", "excess_score", "pick_rank", "open_gap_pct",
    "entry_adj_px", "exit_adj_px", "hold_days", "exit_reason", "ret_pct", "peak_held_pct",
    "mfe_h_20", "mfe_h_30", "mfe_h_40", "mfe_h_60", "vol_x_60", "is_td60_2x", "is_flop20",
]


def _three_windows(df: pd.DataFrame, dates: np.ndarray, extra: dict | None = None) -> dict:
    out = {
        "IS_21_24": p6.north_star_metrics(df, dates, p6.TUNE_START, p6.TUNE_END),
        "OOS_25_26": p6.north_star_metrics(df, dates, p6.BLIND_START, p6.CUTOFF_DATE),
        "FIVE_Y_22_26": p6.north_star_metrics(df, dates, p6.FIVE_Y_START, p6.CUTOFF_DATE),
    }
    if extra:
        out.update(extra)
    return out


def _format_5y_df(df_full: pd.DataFrame, default_slot: str) -> pd.DataFrame:
    sub = df_full[df_full["signal_date"] >= p6.FIVE_Y_START].copy().reset_index(drop=True)
    if sub.empty:
        return pd.DataFrame(columns=EXPORT_COLS)
    sub.insert(0, "trade_no", np.arange(1, len(sub) + 1))
    if "slot" not in sub.columns:
        sub["slot"] = default_slot
    sub["strategy_cn"] = sub["orig_strat"].map(STRAT_CN).fillna(sub["orig_strat"])
    sub["is_td60_2x"] = ((sub["mfe_h_60"] >= 40.0) & (sub["vol_x_60"] >= 2.0)).astype(int)
    sub["is_flop20"] = (sub["mfe_h_20"] < 5.0).astype(int)
    return sub[EXPORT_COLS]


def run_sim_worker(sig_dir: Path, out_json: Path, csv_dir: Path, is_trunc: bool) -> None:
    env = ms.SlimSimEnv(sig_dir)
    s1, t1 = env.load_sig_dict("s1_v21_sigs.parquet")
    s2, t2 = env.load_sig_dict("s2_rot1_sigs.parquet")
    s3, t3 = env.load_sig_dict("s3_c_sigs.parquet")
    thrs = {"S1": int(t1), "S2": int(t2), "S3": int(t3)}
    assert thrs == {"S1": 133, "S2": 91, "S3": 118}, f"Threshold mismatch: {thrs}"

    r_s1 = ms.simulate_portfolio(env, {"S1": s1}, {"S1": 133}, allow_strats=("S1",), arbiter_mode="priority", priority=("S1",))
    r_s2 = ms.simulate_portfolio(env, {"S2": s2}, {"S2": 91}, allow_strats=("S2",), arbiter_mode="priority", priority=("S2",))
    r_s3 = ms.simulate_portfolio(env, {"S3": s3}, {"S3": 118}, allow_strats=("S3",), arbiter_mode="priority", priority=("S3",))
    r_slot1 = ms.simulate_portfolio(
        env, {"S1": s1, "S2": s2}, {"S1": 133, "S2": 91},
        allow_strats=("S1", "S2"), arbiter_mode="A3b", priority=("S1", "S2"), record_collisions=True,
    )
    r_dual = ms.simulate_dual_slot(
        env, {"S1": s1, "S2": s2, "S3": s3}, {"S1": 133, "S2": 91, "S3": 118}, slot1_arbiter="A3b",
    )
    r_single_a3b = ms.simulate_portfolio(
        env, {"S1": s1, "S2": s2, "S3": s3}, {"S1": 133, "S2": 91, "S3": 118},
        allow_strats=("S1", "S2", "S3"), arbiter_mode="A3b", record_collisions=True,
    )

    runs = {
        "POLICY_V3": {"trades": r_s1["trades"], "daily_ret": r_s1["daily_ret"], "util_pct": r_s1["util_pct"]},
        "ROTATION_V3": {"trades": r_s2["trades"], "daily_ret": r_s2["daily_ret"], "util_pct": r_s2["util_pct"]},
        "MAINTREND_V3": {"trades": r_s3["trades"], "daily_ret": r_s3["daily_ret"], "util_pct": r_s3["util_pct"]},
        "SLOT1_POLICY_ROT_V3": {"trades": r_slot1["trades"], "daily_ret": r_slot1["daily_ret"], "util_pct": r_slot1["util_pct"]},
        "DUAL_SLOT_50_50": {"trades": r_dual["uniq"], "daily_ret": r_dual["daily_ret"], "util_pct": r_dual["util_pct"]},
        "SINGLE_100_A3B_CTRL": {"trades": r_single_a3b["trades"], "daily_ret": r_single_a3b["daily_ret"], "util_pct": r_single_a3b["util_pct"]},
    }

    if is_trunc:
        t_out = {}
        for k, rv in runs.items():
            tr_p = csv_dir / f"trunc_tr_{k}.csv"
            nav_p = csv_dir / f"trunc_nav_{k}.npy"
            rv["trades"].to_csv(tr_p, index=False)
            np.save(nav_p, rv["daily_ret"])
            t_out[k] = {"tr": str(tr_p), "nav": str(nav_p)}
        (csv_dir / "trunc_dates.json").write_text(json.dumps(env.dates.tolist()), encoding="utf-8")
        rss_val = p6.rss_mb()
        assert rss_val < 600.0, f"Trunc sim RSS exceeded 600 MB: {rss_val}"
        out_json.write_text(json.dumps({"keys": t_out, "rss_mb": rss_val}, indent=2), encoding="utf-8")
        return

    metrics = {}
    for k, rv in runs.items():
        extra = {"util_pct": rv["util_pct"]}
        if k == "DUAL_SLOT_50_50":
            extra.update({
                "slot1_util_pct": r_dual["slot1_util_pct"],
                "slot2_util_pct": r_dual["slot2_util_pct"],
                "n_raw": r_dual["n_raw"],
                "n_unique": r_dual["n_unique"],
                "n_same_ticker_overlap": r_dual["n_same_ticker_overlap"],
                "n_slot1_same_day_collisions": r_dual["n_slot1_same_day_collisions"],
                "n_slot1_holding_mutex": r_dual["n_slot1_holding_mutex"],
                "n_cross_slot_same_day": r_dual["n_cross_slot_same_day"],
            })
        elif k in ("SLOT1_POLICY_ROT_V3", "SINGLE_100_A3B_CTRL"):
            cdf = r_slot1["collisions"] if k == "SLOT1_POLICY_ROT_V3" else r_single_a3b["collisions"]
            extra["n_same_day_collisions"] = int((cdf["collision_type"] == "SAME_DAY_FLAT").sum()) if not cdf.empty else 0
            extra["n_holding_mutex"] = int((cdf["collision_type"] == "HOLDING_MUTEX").sum()) if not cdf.empty else 0
        metrics[k] = _three_windows(rv["trades"], env.dates, extra)

    # Assert exact V3.0 parity checkpoints
    assert metrics["POLICY_V3"]["IS_21_24"]["n_trades"] == 9 and abs(metrics["POLICY_V3"]["IS_21_24"]["mfe60_ge40_vol2x_pct"] - 44.44) < 0.05
    assert metrics["POLICY_V3"]["OOS_25_26"]["n_trades"] == 3 and metrics["POLICY_V3"]["OOS_25_26"]["mfe40_ge20_pct"] == 100.0
    assert metrics["POLICY_V3"]["FIVE_Y_22_26"]["n_trades"] == 11 and abs(metrics["POLICY_V3"]["FIVE_Y_22_26"]["mfe60_ge40_vol2x_pct"] - 36.36) < 0.05
    assert metrics["ROTATION_V3"]["IS_21_24"]["n_trades"] == 21 and abs(metrics["ROTATION_V3"]["IS_21_24"]["mfe60_ge40_vol2x_pct"] - 38.10) < 0.05
    assert metrics["ROTATION_V3"]["OOS_25_26"]["n_trades"] == 9 and abs(metrics["ROTATION_V3"]["OOS_25_26"]["mfe60_ge40_vol2x_pct"] - 55.56) < 0.05
    assert metrics["ROTATION_V3"]["FIVE_Y_22_26"]["n_trades"] == 21 and abs(metrics["ROTATION_V3"]["FIVE_Y_22_26"]["mfe60_ge40_vol2x_pct"] - 47.62) < 0.05
    assert metrics["MAINTREND_V3"]["IS_21_24"]["n_trades"] == 17 and abs(metrics["MAINTREND_V3"]["IS_21_24"]["mfe60_ge40_vol2x_pct"] - 41.18) < 0.05
    assert metrics["MAINTREND_V3"]["OOS_25_26"]["n_trades"] == 9 and abs(metrics["MAINTREND_V3"]["OOS_25_26"]["mfe60_ge40_vol2x_pct"] - 66.67) < 0.05
    assert metrics["MAINTREND_V3"]["FIVE_Y_22_26"]["n_trades"] == 19 and abs(metrics["MAINTREND_V3"]["FIVE_Y_22_26"]["mfe60_ge40_vol2x_pct"] - 57.89) < 0.05
    assert metrics["DUAL_SLOT_50_50"]["IS_21_24"]["n_trades"] == 45 and abs(metrics["DUAL_SLOT_50_50"]["IS_21_24"]["mfe60_ge40_vol2x_pct"] - 37.78) < 0.05
    assert metrics["DUAL_SLOT_50_50"]["OOS_25_26"]["n_trades"] == 20 and abs(metrics["DUAL_SLOT_50_50"]["OOS_25_26"]["mfe60_ge40_vol2x_pct"] - 55.00) < 0.05
    assert metrics["DUAL_SLOT_50_50"]["FIVE_Y_22_26"]["n_trades"] == 49 and abs(metrics["DUAL_SLOT_50_50"]["FIVE_Y_22_26"]["mfe60_ge40_vol2x_pct"] - 46.94) < 0.05
    assert metrics["DUAL_SLOT_50_50"]["n_same_ticker_overlap"] == 0

    csv_map = [
        ("trades_5y_policy_v3.csv", "STANDALONE_POLICY", r_s1["trades"]),
        ("trades_5y_rotation_v3.csv", "STANDALONE_ROTATION", r_s2["trades"]),
        ("trades_5y_maintrend_v3.csv", "STANDALONE_MAINTREND", r_s3["trades"]),
        ("trades_5y_slot1_policy_rot_v3.csv", "SLOT1_S1_S2", r_slot1["trades"]),
        ("trades_5y_dual_slot_v3.csv", "DUAL_SLOT_50_50", r_dual["uniq"]),
    ]
    for fn, slot_lbl, df_r in csv_map:
        _format_5y_df(df_r, slot_lbl).to_csv(csv_dir / fn, index=False, encoding="utf-8-sig")

    all_tr = pd.concat([rv["trades"] for rv in runs.values()], ignore_index=True).drop_duplicates(
        subset=["ticker", "entry_date", "exit_date", "exit_reason"]
    )
    kl_res = p6.kline_reconcile_trades(all_tr)
    assert kl_res["passed"], f"K-line recon FAILED: {kl_res}"

    open_eod = {}
    for k in ("POLICY_V3", "ROTATION_V3", "MAINTREND_V3", "SLOT1_POLICY_ROT_V3", "DUAL_SLOT_50_50"):
        df_k = runs[k]["trades"]
        op_df = df_k[df_k["exit_reason"] == "HOLDING_OPEN_EOD"] if not df_k.empty else pd.DataFrame()
        open_eod[k] = op_df[["orig_strat", "ticker", "name", "signal_date", "entry_date"]].to_dict("records") if not op_df.empty else []

    ref_dir = sig_dir / "_full_ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for k, rv in runs.items():
        rv["trades"].to_csv(ref_dir / f"full_tr_{k}.csv", index=False)
        np.save(ref_dir / f"full_nav_{k}.npy", rv["daily_ret"])
    np.save(ref_dir / "full_dates.npy", env.dates)

    rss_val = p6.rss_mb()
    assert rss_val < 600.0, f"Full sim RSS exceeded 600 MB: {rss_val}"
    out_obj = {"metrics": metrics, "kline_recon": kl_res, "open_eod": open_eod, "sim_rss_mb": rss_val}
    out_json.write_text(json.dumps(p6.clean_json(out_obj), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--trunc", action="store_true")
    args = ap.parse_args()
    run_sim_worker(Path(args.sig_dir), Path(args.out_json), Path(args.csv_dir), args.trunc)
