#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_track1_part4_5.py — Execute Track 1 Tasks 4 (Theme Cross-Score) and 5 (Gate 4 Orthogonality)."""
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
import pyarrow.parquet as pq

CUR_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CUR_DIR))
import _track1_lib as t1  # noqa: E402


def run_task4(data: dict) -> pd.DataFrame:
    board = data["board"]
    cal, cal_d2i, c300_ret = data["cal"], data["cal_d2i"], data["c300_ret"]
    bb = board[board["buyable"]].copy()

    universes = [
        ("BOARD_ALL", bb),
        ("BOARD_UNMENTIONED", bb[bb["raw_n_kol_total"] == 0]),
        ("BOARD_10CM_ALL", bb[bb["mkt"].isin(["SH10", "SZ10"])]),
        ("BOARD_10CM_UNMENTIONED", bb[bb["mkt"].isin(["SH10", "SZ10"]) & (bb["raw_n_kol_total"] == 0)]),
        ("BOARD_20CM_ALL", bb[bb["mkt"] == "20cm"]),
        ("BOARD_20CM_UNMENTIONED", bb[(bb["mkt"] == "20cm") & (bb["raw_n_kol_total"] == 0)]),
    ]
    for c_nm in ["10cm_1to2", "10cm_2to3", "10cm_3to4", "10cm_4to5+", "10cm_shouyin", "20cm_1to2", "20cm_2plus"]:
        universes.append((f"COHORT_{c_nm}", bb[bb["cohort"] == c_nm]))

    def _th_specs(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
        return [
            ("baseline", "universe_all", pd.Series(True, index=df.index)),
            ("theme_grade", "主攻", df["mapped_th_grade"] == "主攻"),
            ("theme_grade", "轮动观察", df["mapped_th_grade"] == "轮动观察"),
            ("theme_grade", "分歧", df["mapped_th_grade"] == "分歧"),
            ("theme_grade", "退潮避坑", df["mapped_th_grade"] == "退潮避坑"),
            ("theme_grade", "低置信参考", df["mapped_th_grade"] == "低置信参考"),
            ("theme_grade", "无题材提及", df["mapped_th_grade"] == "无题材提及"),
            ("theme_flag", "has_主攻_flag", df["mapped_th_main"] == 1),
            ("theme_flag", "has_退潮避坑_flag", df["mapped_th_fade"] == 1),
            ("weighted_th_strict_net", "th_strict_net>=4", df["mapped_th_strict_net"] >= 4),
            ("weighted_th_strict_net", "th_strict_net>=2", df["mapped_th_strict_net"] >= 2),
            ("weighted_th_strict_net", "th_strict_net>0", df["mapped_th_strict_net"] > 0),
            ("weighted_th_strict_net", "th_strict_net==0", df["mapped_th_strict_net"] == 0),
            ("weighted_th_strict_net", "th_strict_net<0", df["mapped_th_strict_net"] < 0),
            ("weighted_th_strict_net", "th_strict_net<=-2", df["mapped_th_strict_net"] <= -2),
            ("weighted_th_strict_net", "th_strict_net<=-4", df["mapped_th_strict_net"] <= -4),
            ("unweighted_th_raw_net", "th_raw_net>=3", df["mapped_th_raw_net"] >= 3),
            ("unweighted_th_raw_net", "th_raw_net>=2", df["mapped_th_raw_net"] >= 2),
            ("unweighted_th_raw_net", "th_raw_net>=1", df["mapped_th_raw_net"] >= 1),
            ("unweighted_th_raw_net", "th_raw_net==0", df["mapped_th_raw_net"] == 0),
            ("unweighted_th_raw_net", "th_raw_net<0", df["mapped_th_raw_net"] < 0),
            ("unweighted_th_raw_net", "th_raw_net<=-2", df["mapped_th_raw_net"] <= -2),
        ]

    rows = []
    for unm, udf in universes:
        for wnm, lo, hi in t1.WINDOWS:
            wdf = udf[(udf["buy_date"] >= lo) & (udf["buy_date"] <= hi)]
            for sgrp, snm, mask in _th_specs(wdf):
                sub = wdf[mask]
                for mode in ("t1", "s2"):
                    m = t1.eval_d15_metrics(sub, cal, cal_d2i, c300_ret, lo, hi, mode)
                    rows.append({
                        "window": wnm, "universe": unm, "signal_group": sgrp, "signal_name": snm,
                        "exit_mode": mode, **m,
                    })
    return pd.DataFrame(rows)


def _corr_pair(x: pd.Series, y: pd.Series) -> tuple[int, float, float]:
    ok = x.notna() & y.notna() & np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 5:
        return n, np.nan, np.nan
    xv, yv = x[ok].to_numpy(float), y[ok].to_numpy(float)
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return n, np.nan, np.nan
    pr = float(np.corrcoef(xv, yv)[0, 1])
    sr = float(pd.Series(xv).corr(pd.Series(yv), method="spearman"))
    return n, round(pr, 4), round(sr, 4)


def _jaccard(a: pd.Series, b: pd.Series) -> tuple[int, int, int, float, float, float]:
    aa = a.fillna(False).to_numpy(bool)
    bb = b.fillna(False).to_numpy(bool)
    na, nb, nab = int(aa.sum()), int(bb.sum()), int((aa & bb).sum())
    uni = int((aa | bb).sum())
    jac = round(nab / uni, 4) if uni > 0 else np.nan
    p_ba = round(nab / na, 4) if na > 0 else np.nan
    p_ab = round(nab / nb, 4) if nb > 0 else np.nan
    return na, nb, nab, jac, p_ba, p_ab


def run_task5(data: dict) -> pd.DataFrame:
    board = data["board"].copy()
    assert (board["sig_date"] < board["buy_date"]).all(), "PIT VIOLATION in sig_date"
    board = t1.attach_sw_pit_fast(board, "sig_date", "code6")
    t2 = pq.read_table(
        t1.T2_PQ,
        columns=[
            "trade_date", "theme_layer", "theme_name",
            "score_track1_info", "score_track2_money", "score_track4_reflex",
            "F_zt_breadth_2d", "F_amt_share_2d_chg",
        ],
        filters=[("trade_date", ">=", "2025-12-15"), ("theme_layer", "==", "SW2")],
    ).to_pandas()
    t2["trade_date"] = t2["trade_date"].astype(str).str[:10]
    m = board.merge(t2, left_on=["sig_date", "sw2"], right_on=["trade_date", "theme_name"], how="left")
    m["stock_th_strict_net"] = m["mapped_th_strict_net"]
    for c in ("sig_lhb_inst_net_yi", "sig_lhb_youzi_net_yi", "sig_lhb_quant_net_yi"):
        m[f"{c}_fill0"] = m[c].fillna(0.0)

    tgb_feats = [
        ("strict_net_score", lambda d: d["strict_net_score"] >= 2, "strict_net>=2"),
        ("strict_bull_pts", lambda d: d["strict_bull_pts"] >= 2, "strict_bull>=2"),
        ("rel_net_score", lambda d: d["rel_net_score"] >= 0.5, "rel_net>=0.5"),
        ("raw_n_kol_total", lambda d: d["raw_n_kol_total"] >= 1, "raw_tot>=1"),
        ("raw_n_bull", lambda d: d["raw_n_bull"] >= 1, "raw_bull>=1"),
        ("stock_th_strict_net", lambda d: d["stock_th_strict_net"] >= 2, "th_strict>=2"),
    ]
    ext_specs = [
        ("table2", "score_track1_info", "top20pct", False),
        ("table2", "score_track2_money", "top20pct", False),
        ("table2", "score_track4_reflex", "top20pct", False),
        ("table2", "F_zt_breadth_2d", "top20pct", False),
        ("table2", "F_amt_share_2d_chg", "top20pct", False),
        ("liquidity", "sig_amt_yi", "top20pct", False),
        ("liquidity", "sig_turn_pct", "top20pct", False),
        ("liquidity", "sig_amt_rk_pct", "ge_0.80", False),
        ("lhb", "sig_lhb_inst_net_yi", "gt_0.3_or_0", True),
        ("lhb", "sig_lhb_youzi_net_yi", "gt_0.3_or_0", True),
        ("lhb", "sig_lhb_quant_net_yi", "gt_0.2_or_0", True),
        ("lhb", "sig_lhb_lasa_buy_pct", "ge_20", False),
    ]

    rows = []
    for wnm, lo, hi in t1.WINDOWS[:2]:  # LONG and DENSE
        wdf = m[(m["buy_date"] >= lo) & (m["buy_date"] <= hi)].copy()
        scopes = [("ALL_BOARD", wdf), ("TGB_MENTIONED_BOARD", wdf[wdf["raw_n_kol_total"] >= 1])]
        for scp_nm, sdf in scopes:
            for tf_col, tf_fn, tf_lbl in tgb_feats:
                a_bin = tf_fn(sdf)
                for e_grp, e_col, e_rule, has_fill0 in ext_specs:
                    n, pr, sr = _corr_pair(sdf[tf_col], sdf[e_col])
                    if e_rule == "top20pct" and sdf[e_col].notna().sum() >= 10:
                        q80 = float(sdf[e_col].quantile(0.80))
                        b_bin = sdf[e_col] >= q80
                        e_lbl = f"{e_col}>=q80({q80:.3g})"
                    elif e_rule == "ge_0.80":
                        b_bin = sdf[e_col] >= 0.80
                        e_lbl = f"{e_col}>=0.80"
                    elif e_rule == "gt_0.3_or_0":
                        b_bin = sdf[e_col].fillna(0.0) > 0.30
                        e_lbl = f"{e_col}>0.30"
                    elif e_rule == "gt_0.2_or_0":
                        b_bin = sdf[e_col].fillna(0.0) > 0.20
                        e_lbl = f"{e_col}>0.20"
                    else:
                        b_bin = sdf[e_col].fillna(-1.0) >= 20.0
                        e_lbl = f"{e_col}>=20"
                    na, nb, nab, jac, p_ba, p_ab = _jaccard(a_bin, b_bin)
                    rows.append({
                        "window": wnm, "scope": scp_nm, "tgb_feature": tf_col, "tgb_bin": tf_lbl,
                        "ext_group": e_grp, "ext_feature": e_col, "ext_bin": e_lbl,
                        "n_corr": n, "pearson_r": pr, "abs_pearson_r": abs(pr) if pd.notna(pr) else np.nan,
                        "spearman_r": sr, "n_tgb_bin": na, "n_ext_bin": nb, "n_both": nab,
                        "jaccard": jac, "p_ext_given_tgb": p_ba, "p_tgb_given_ext": p_ab,
                    })
                    if has_fill0 and scp_nm == "ALL_BOARD":
                        n0, pr0, sr0 = _corr_pair(sdf[tf_col], sdf[f"{e_col}_fill0"])
                        rows.append({
                            "window": wnm, "scope": "ALL_BOARD_FILL0", "tgb_feature": tf_col, "tgb_bin": tf_lbl,
                            "ext_group": e_grp, "ext_feature": f"{e_col}_fill0", "ext_bin": e_lbl,
                            "n_corr": n0, "pearson_r": pr0, "abs_pearson_r": abs(pr0) if pd.notna(pr0) else np.nan,
                            "spearman_r": sr0, "n_tgb_bin": na, "n_ext_bin": nb, "n_both": nab,
                            "jaccard": jac, "p_ext_given_tgb": p_ba, "p_tgb_given_ext": p_ab,
                        })

    # Also scan individual board cohorts for any hidden |r| >= 0.60
    cohort_alerts = []
    for wnm, lo, hi in t1.WINDOWS[:2]:
        wdf = m[(m["buy_date"] >= lo) & (m["buy_date"] <= hi)]
        for c_nm, cdf in wdf.groupby("cohort"):
            for tf_col, _, _ in tgb_feats:
                for e_grp, e_col, _, _ in ext_specs:
                    n, pr, _ = _corr_pair(cdf[tf_col], cdf[e_col])
                    if n >= 30 and pd.notna(pr) and abs(pr) >= 0.60:
                        cohort_alerts.append((wnm, c_nm, tf_col, e_col, n, pr))
    if cohort_alerts:
        print("COHORT |r|>=0.60 ALERTS:", cohort_alerts, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    t1.OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = t1.build_master_datasets()
    print(f"Master loaded in {time.time()-t0:.2f}s", flush=True)

    df4 = run_task4(data)
    df4.to_csv(t1.OUT_DIR / "gate1_theme_cross_score.csv", index=False)
    print(f"Task 4 saved: {len(df4)} rows ({time.time()-t0:.2f}s)", flush=True)

    df5 = run_task5(data)
    df5.to_csv(t1.OUT_DIR / "gate4_orthogonality.csv", index=False)
    max_r = df5["abs_pearson_r"].max()
    ge60 = df5[df5["abs_pearson_r"] >= 0.60]
    print(f"Task 5 saved: {len(df5)} rows | max|r|={max_r:.4f} | pairs>=0.60: {len(ge60)} ({time.time()-t0:.2f}s)", flush=True)
    if not ge60.empty:
        print(ge60[["window", "scope", "tgb_feature", "ext_feature", "n_corr", "pearson_r"]].to_string(index=False))


if __name__ == "__main__":
    main()
