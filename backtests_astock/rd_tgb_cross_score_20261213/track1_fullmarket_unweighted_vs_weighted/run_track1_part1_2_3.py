#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track1_part1_2_3.py — Execute Track 1 Tasks 1, 2, 3 cleanly on rolling PIT data."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CUR_DIR))
import _track1_lib as t1  # noqa: E402


def run_task1(data: dict) -> pd.DataFrame:
    tgb, board = data["tgb"], data["board"]
    cal, cal_d2i, c300_ret = data["cal"], data["cal_d2i"], data["c300_ret"]

    universes = [
        ("ALL_TGB_BUYABLE", tgb[tgb["buyable"]].copy()),
        ("BOARD_ALL", board[board["buyable"]].copy()),
        ("BOARD_10CM_ALL", board[board["buyable"] & board["mkt"].isin(["SH10", "SZ10"])].copy()),
        ("BOARD_20CM_ALL", board[board["buyable"] & (board["mkt"] == "20cm")].copy()),
    ]
    for c_nm in ["10cm_1to2", "10cm_2to3", "10cm_3to4", "10cm_4to5+", "10cm_shouyin", "20cm_1to2", "20cm_2plus"]:
        universes.append((f"COHORT_{c_nm}", board[board["buyable"] & (board["cohort"] == c_nm)].copy()))

    def _sig_specs(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
        return [
            ("baseline", "universe_all", pd.Series(True, index=df.index)),
            ("weighted_strict_grade", "S", df["strict_grade"] == "S"),
            ("weighted_strict_grade", "A", df["strict_grade"] == "A"),
            ("weighted_strict_grade", "B", df["strict_grade"] == "B"),
            ("weighted_strict_grade", "S_or_A", df["strict_grade"].isin(["S", "A"])),
            ("weighted_strict_grade", "S_A_B", df["strict_grade"].isin(["S", "A", "B"])),
            ("weighted_strict_grade", "分歧", df["strict_grade"] == "分歧"),
            ("weighted_strict_grade", "避坑", df["strict_grade"] == "避坑"),
            ("weighted_strict_grade", "低置信/锚定", df["strict_grade"] == "低置信/锚定"),
            ("weighted_strict_grade", "无个股提及", df["strict_grade"] == "无个股提及"),
            ("weighted_strict_pts", "strict_bull_pts>=2", df["strict_bull_pts"] >= 2),
            ("weighted_strict_pts", "strict_bull_pts>=3", df["strict_bull_pts"] >= 3),
            ("weighted_strict_pts", "strict_bull_pts>=4", df["strict_bull_pts"] >= 4),
            ("weighted_rel", "rel_net_score>0", df["rel_net_score"] > 0),
            ("weighted_rel", "rel_net_score>=0.5", df["rel_net_score"] >= 0.5),
            ("weighted_rel", "rel_net_score>=1.0", df["rel_net_score"] >= 1.0),
            ("weighted_rel", "rel_bull_score>0", df["rel_bull_score"] > 0),
            ("weighted_rel", "rel_bull_score>=0.5", df["rel_bull_score"] >= 0.5),
            ("weighted_rel", "rel_bull_score>=1.0", df["rel_bull_score"] >= 1.0),
            ("unweighted_ctrl", "raw_n_kol_total>=1", df["raw_n_kol_total"] >= 1),
            ("unweighted_ctrl", "raw_n_bull>=1", df["raw_n_bull"] >= 1),
            ("unweighted_ctrl", "raw_n_bull>=2", df["raw_n_bull"] >= 2),
            ("unweighted_ctrl", "raw_n_bull>=3", df["raw_n_bull"] >= 3),
            ("unweighted_ctrl", "raw_n_bull_cm>=1", df["raw_n_bull_cm"] >= 1),
            ("unweighted_ctrl", "raw_n_bull_cm>=2", df["raw_n_bull_cm"] >= 2),
            ("unweighted_ctrl", "raw_n_bull_cm>=3", df["raw_n_bull_cm"] >= 3),
            ("unweighted_ctrl", "raw_n_bull_buy>=1", df["raw_n_bull_buy"] >= 1),
            ("unweighted_ctrl", "raw_n_bull_buy>=2", df["raw_n_bull_buy"] >= 2),
            ("unweighted_ctrl", "raw_net_bull>=2", df["raw_net_bull"] >= 2),
            ("unweighted_ctrl", "raw_hconv_bull>=1", df["raw_hconv_bull"] >= 1),
        ]

    rows = []
    for unm, udf in universes:
        for wnm, lo, hi in t1.WINDOWS:
            wdf = udf[(udf["buy_date"] >= lo) & (udf["buy_date"] <= hi)]
            for sgrp, snm, mask in _sig_specs(wdf):
                if unm == "ALL_TGB_BUYABLE" and snm == "无个股提及":
                    continue
                sub = wdf[mask]
                for mode in ("t1", "s2"):
                    m = t1.eval_d15_metrics(sub, cal, cal_d2i, c300_ret, lo, hi, mode)
                    rows.append({
                        "window": wnm, "universe": unm, "signal_group": sgrp, "signal_name": snm,
                        "exit_mode": mode, **m,
                    })
    return pd.DataFrame(rows)


def run_task2(data: dict) -> pd.DataFrame:
    tgb, board, sfc = data["tgb"], data["board"], data["sfc"]
    cal, cal_d2i, c300_ret = data["cal"], data["cal_d2i"], data["c300_ret"]
    zt_df = sfc[["date", "code6", "is_zt"]].rename(columns={"date": "buy_date"})
    tgb_b = tgb[tgb["buyable"]].merge(zt_df, on=["buy_date", "code6"], how="left")
    board_b = board[board["buyable"]].copy()

    universes = [
        ("BOARD_ALL", board_b),
        ("BOARD_10CM_ALL", board_b[board_b["mkt"].isin(["SH10", "SZ10"])]),
        ("BOARD_20CM_ALL", board_b[board_b["mkt"] == "20cm"]),
        ("ALL_TGB_BUYABLE", tgb_b),
    ]
    for c_nm in ["10cm_1to2", "10cm_2to3", "10cm_3to4", "10cm_4to5+", "10cm_shouyin", "20cm_1to2", "20cm_2plus"]:
        universes.append((f"COHORT_{c_nm}", board_b[board_b["cohort"] == c_nm]))

    rows = []
    for unm, udf in universes:
        for wnm, lo, hi in t1.WINDOWS:
            wdf = udf[(udf["buy_date"] >= lo) & (udf["buy_date"] <= hi)]
            for bvar in ("raw_n_kol_total", "raw_n_bull"):
                buckets = [
                    ("ALL", pd.Series(True, index=wdf.index)),
                    ("0", wdf[bvar] == 0),
                    ("1+", wdf[bvar] >= 1),
                    ("1", wdf[bvar] == 1),
                    ("2", wdf[bvar] == 2),
                    ("3", wdf[bvar] == 3),
                    ("4+", wdf[bvar] >= 4),
                ]
                for bkt, mask in buckets:
                    if unm == "ALL_TGB_BUYABLE" and bvar == "raw_n_kol_total" and bkt == "0":
                        continue
                    sub = wdf[mask]
                    op_m = round(float(sub["op_ret%"].mean()), 2) if len(sub) else np.nan
                    d0_m = round(float(sub["d0_ret%"].mean()), 2) if len(sub) else np.nan
                    zt_r = round(float(sub["is_zt"].fillna(False).mean() * 100.0), 1) if len(sub) else np.nan
                    for mode in ("t1", "s2"):
                        m = t1.eval_d15_metrics(sub, cal, cal_d2i, c300_ret, lo, hi, mode)
                        rows.append({
                            "window": wnm, "universe": unm, "bucket_var": bvar, "bucket": bkt,
                            "exit_mode": mode, "all_buyable_n": int(len(sub)),
                            "avg_op_ret%": op_m, "avg_d0_ret%": d0_m, "zt_seal_rate%": zt_r,
                            **m,
                        })
    return pd.DataFrame(rows)


def _holder_metrics(sub: pd.DataFrame) -> dict[str, Any]:
    if sub.empty:
        return {
            "hold_n": 0, "hold_days": 0, "avg_op_ret%": np.nan,
            "d0_ret%": np.nan, "d1_hold%": np.nan, "avoid_wr%": np.nan, "d1_avoid_wr%": np.nan, "d0_drop5%": np.nan,
            "hold_st5c_n": 0, "hold_st5c_d0%": np.nan, "hold_st5c_d1h%": np.nan, "hold_st5c_awr%": np.nan,
            "hold_st5_best_d0%": np.nan, "hold_st5_worst_d0%": np.nan,
            "hold_ind_n": 0, "hold_ind_d0%": np.nan, "hold_ind_d1h%": np.nan, "hold_ind_awr%": np.nan,
        }
    r0 = sub["d0_ret%"].to_numpy(float)
    r1 = sub["d1_hold%"].dropna().to_numpy(float)
    g_day = sub.groupby("buy_date", sort=False)
    n_days = int(len(g_day))
    if n_days > 5:
        dstat = pd.DataFrame({"buy_date": g_day.size().index, "cnt": g_day.size().values, "d0": g_day["d0_ret%"].mean().values})
        t5c = set(dstat.sort_values(["cnt", "buy_date"], ascending=[False, True]).head(5)["buy_date"])
        vc = sub[~sub["buy_date"].isin(t5c)]
        t5b = set(dstat.sort_values(["d0", "buy_date"], ascending=[False, True]).head(5)["buy_date"])
        vb = sub[~sub["buy_date"].isin(t5b)]
        t5w = set(dstat.sort_values(["d0", "buy_date"], ascending=[True, True]).head(5)["buy_date"])
        vw = sub[~sub["buy_date"].isin(t5w)]
        st5_vals = {
            "hold_st5c_n": int(len(vc)),
            "hold_st5c_d0%": round(float(vc["d0_ret%"].mean()), 2),
            "hold_st5c_d1h%": round(float(vc["d1_hold%"].mean()), 2) if vc["d1_hold%"].notna().any() else np.nan,
            "hold_st5c_awr%": round(float((vc["d0_ret%"] < 0).mean() * 100.0), 1),
            "hold_st5_best_d0%": round(float(vb["d0_ret%"].mean()), 2),
            "hold_st5_worst_d0%": round(float(vw["d0_ret%"].mean()), 2),
        }
    else:
        st5_vals = {
            "hold_st5c_n": 0, "hold_st5c_d0%": np.nan, "hold_st5c_d1h%": np.nan,
            "hold_st5c_awr%": np.nan, "hold_st5_best_d0%": np.nan, "hold_st5_worst_d0%": np.nan,
        }
    vi = sub[sub["c300_buy_ret"] > -0.015]
    return {
        "hold_n": int(len(sub)), "hold_days": n_days,
        "avg_op_ret%": round(float(sub["op_ret%"].mean()), 2),
        "d0_ret%": round(float(r0.mean()), 2),
        "d1_hold%": round(float(r1.mean()), 2) if len(r1) else np.nan,
        "avoid_wr%": round(float((r0 < 0).mean() * 100.0), 1),
        "d1_avoid_wr%": round(float((r1 < 0).mean() * 100.0), 1) if len(r1) else np.nan,
        "d0_drop5%": round(float((r0 <= -5.0).mean() * 100.0), 1),
        **st5_vals,
        "hold_ind_n": int(len(vi)),
        "hold_ind_d0%": round(float(vi["d0_ret%"].mean()), 2) if len(vi) else np.nan,
        "hold_ind_d1h%": round(float(vi["d1_hold%"].mean()), 2) if vi["d1_hold%"].notna().any() else np.nan,
        "hold_ind_awr%": round(float((vi["d0_ret%"] < 0).mean() * 100.0), 1) if len(vi) else np.nan,
    }


def run_task3(data: dict) -> pd.DataFrame:
    tgb, board = data["tgb"], data["board"]
    cal, cal_d2i, c300_ret = data["cal"], data["cal_d2i"], data["c300_ret"]
    board_tgb = board[board["raw_n_kol_total"] >= 1].merge(
        tgb[["buy_date", "code6", "d1_hold%"]], on=["buy_date", "code6"], how="left"
    )
    universes = [("ALL_TGB", tgb), ("BOARD_TGB", board_tgb)]

    def _bear_specs(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
        return [
            ("baseline", "all_tgb", pd.Series(True, index=df.index)),
            ("baseline", "raw_n_bull>=1", df["raw_n_bull"] >= 1),
            ("baseline", "no_bear_ctrl", (df["strict_avoid_pts"] == 0) & (df["strict_avoid_d"] == 0) & (df["raw_n_bear"] == 0)),
            ("ab_avoid", "strict_avoid_pts<0", df["strict_avoid_pts"] < 0),
            ("ab_avoid", "strict_grade==避坑", df["strict_grade"] == "避坑"),
            ("ab_avoid", "strict_grade==分歧", df["strict_grade"] == "分歧"),
            ("rel_avoid", "rel_avoid_score<0", df["rel_avoid_score"] < 0),
            ("rel_avoid", "rel_avoid_score<=-0.5", df["rel_avoid_score"] <= -0.5),
            ("unweighted_bear", "raw_n_bear>=1", df["raw_n_bear"] >= 1),
            ("unweighted_bear", "raw_n_bear>=2", df["raw_n_bear"] >= 2),
            ("d_tier_anti", "strict_avoid_d>=1", df["strict_avoid_d"] >= 1),
            ("d_tier_anti", "strict_avoid_d>=2", df["strict_avoid_d"] >= 2),
            ("d_tier_anti", "strict_avoid_d>=1&pts==0", (df["strict_avoid_d"] >= 1) & (df["strict_avoid_pts"] == 0)),
            ("d_tier_anti", "strict_avoid_d>=1&pure_nobull", (df["strict_avoid_d"] >= 1) & (df["strict_avoid_pts"] == 0) & (df["strict_bull_pts"] == 0)),
        ]

    rows = []
    for unm, udf in universes:
        for wnm, lo, hi in t1.WINDOWS:
            wdf = udf[(udf["buy_date"] >= lo) & (udf["buy_date"] <= hi)]
            for sgrp, snm, mask in _bear_specs(wdf):
                sub_all = wdf[mask]
                hm = _holder_metrics(sub_all)
                sub_buy = sub_all[sub_all["buyable"]].copy()
                for mode in ("t1", "s2"):
                    tm = t1.eval_d15_metrics(sub_buy, cal, cal_d2i, c300_ret, lo, hi, mode)
                    rows.append({
                        "window": wnm, "universe": unm, "signal_group": sgrp, "signal_name": snm,
                        "exit_mode": mode, **hm, **tm,
                    })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    t1.OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = t1.build_master_datasets()
    print(f"Master loaded in {time.time()-t0:.2f}s", flush=True)

    df1 = run_task1(data)
    df1.to_csv(t1.OUT_DIR / "gate1_weighted_vs_unweighted.csv", index=False)
    print(f"Task 1 saved: {len(df1)} rows ({time.time()-t0:.2f}s)", flush=True)

    df2 = run_task2(data)
    df2.to_csv(t1.OUT_DIR / "gate1_attention_crowding.csv", index=False)
    print(f"Task 2 saved: {len(df2)} rows ({time.time()-t0:.2f}s)", flush=True)

    df3 = run_task3(data)
    df3.to_csv(t1.OUT_DIR / "gate1_bear_and_d_anti.csv", index=False)
    print(f"Task 3 saved: {len(df3)} rows ({time.time()-t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
