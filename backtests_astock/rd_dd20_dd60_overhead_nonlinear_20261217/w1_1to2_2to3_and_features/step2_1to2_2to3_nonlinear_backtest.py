#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_1to2_2to3_nonlinear_backtest.py — IS->OOS nonlinear dd20/dd60/overhead analysis for s_1to2 & s_2to3."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

RD_OUT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217")
W1_OUT = RD_OUT / "w1_1to2_2to3_and_features"


def _calc_metrics(rets80: np.ndarray, rets120: np.ndarray, rest80: np.ndarray | None = None) -> dict[str, Any]:
    n = len(rets80)
    if n == 0:
        return {
            "N": 0, "WR_pct": np.nan, "mean_80bps_pct": np.nan, "mean_120bps_pct": np.nan,
            "median_80bps_pct": np.nan, "profit_factor_80bps": np.nan, "payoff_ratio_80bps": np.nan,
            "L5_pct": np.nan, "L8_pct": np.nan, "p_ttest": np.nan, "p_mwu": np.nan,
        }
    wins = rets80[rets80 > 0]
    losses = rets80[rets80 <= 0]
    sum_w = float(np.sum(wins))
    sum_l = float(np.abs(np.sum(losses)))
    pf = (sum_w / sum_l) if sum_l > 1e-12 else (99.0 if sum_w > 0 else np.nan)
    payoff = (float(np.mean(wins)) / float(np.abs(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and np.abs(np.mean(losses)) > 1e-12) else np.nan

    p_t = np.nan
    p_u = np.nan
    if rest80 is not None and len(rest80) >= 2 and n >= 2:
        try:
            _, p_t = stats.ttest_ind(rets80, rest80, equal_var=False)
            _, p_u = stats.mannwhitneyu(rets80, rest80, alternative="two-sided")
        except Exception:
            pass
    return {
        "N": int(n),
        "WR_pct": round(float((rets80 > 0).mean() * 100.0), 2),
        "mean_80bps_pct": round(float(np.mean(rets80) * 100.0), 2),
        "mean_120bps_pct": round(float(np.mean(rets120) * 100.0), 2),
        "median_80bps_pct": round(float(np.median(rets80) * 100.0), 2),
        "profit_factor_80bps": round(float(pf), 2) if pd.notna(pf) else np.nan,
        "payoff_ratio_80bps": round(float(payoff), 2) if pd.notna(payoff) else np.nan,
        "L5_pct": round(float((rets80 <= -0.05).mean() * 100.0), 2),
        "L8_pct": round(float((rets80 <= -0.08).mean() * 100.0), 2),
        "p_ttest": round(float(p_t), 4) if pd.notna(p_t) else np.nan,
        "p_mwu": round(float(p_u), 4) if pd.notna(p_u) else np.nan,
    }


def build_five_bin_tables(df: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("dd20_hl", [-999, -0.35, -0.25, -0.18, -0.10, 0.001], ["<-35%", "-35..-25%", "-25..-18%", "-18..-10%", "-10..0%"]),
        ("dd30_hl", [-999, -0.35, -0.25, -0.18, -0.10, 0.001], ["<-35%", "-35..-25%", "-25..-18%", "-18..-10%", "-10..0%"]),
        ("dd60_hl", [-999, -0.35, -0.25, -0.18, -0.10, 0.001], ["<-35%", "-35..-25%", "-25..-18%", "-18..-10%", "-10..0%"]),
        ("overhead_amt_ratio_20d", [-0.01, 0.25, 0.50, 0.70, 0.85, 1.01], ["<25%", "25-50%", "50-70%", "70-85%", ">=85%"]),
        ("overhead_amt_ratio_60d", [-0.01, 0.25, 0.50, 0.70, 0.85, 1.01], ["<25%", "25-50%", "50-70%", "70-85%", ">=85%"]),
        ("days_since_peak_20d", [-1, 1, 5, 10, 15, 999], ["0-1d", "2-5d", "6-10d", "11-15d", ">15d"]),
        ("days_since_peak_60d", [-1, 3, 10, 20, 40, 999], ["0-3d", "4-10d", "11-20d", "21-40d", ">40d"]),
    ]
    rows: list[dict[str, Any]] = []
    for sid in ("s_1to2", "s_2to3"):
        sub = df[df["strategy_id"] == sid].copy()
        periods = [
            ("IS_2021_2024", sub[sub["buy_date"] < "2025-01-01"]),
            ("OOS_2025_2026", sub[sub["buy_date"] >= "2025-01-01"]),
            ("OOS_2026_ONLY", sub[sub["buy_date"] >= "2026-01-01"]),
            ("ALL_2021_2026", sub),
        ]
        for pname, d in periods:
            for col, bins, labels in specs:
                b = pd.cut(d[col], bins=bins, labels=labels, right=True)
                for lb in labels:
                    m = (b == lb).to_numpy(bool)
                    r80 = d.loc[m, "net_ret_080"].to_numpy(float)
                    r120 = d.loc[m, "net_ret_120"].to_numpy(float)
                    rest80 = d.loc[~m, "net_ret_080"].to_numpy(float)
                    met = _calc_metrics(r80, r120, rest80)
                    rows.append({"strategy_id": sid, "period": pname, "feature": col, "bin": lb, **met})
    return pd.DataFrame(rows)


def build_2d_interactions(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sid in ("s_1to2", "s_2to3"):
        sub = df[df["strategy_id"] == sid].copy()
        sub["dd20_g"] = pd.cut(sub["dd20_hl"], [-999, -0.25, -0.18, 0.001], labels=["<-25%", "-25..-18%", ">=-18%"])
        sub["dd60_g"] = pd.cut(sub["dd60_hl"], [-999, -0.25, -0.18, 0.001], labels=["<-25%", "-25..-18%", ">=-18%"])
        sub["ru20_g"] = pd.cut(sub["runup_20d_hl"], [-0.01, 0.25, 0.45, 999], labels=["<25%", "25-45%", ">=45%"])
        sub["zt20_g"] = pd.cut(sub["zt_cnt_20d"], [-1, 0, 1, 999], labels=["0zt", "1zt", ">=2zt"])
        sub["oh60_g"] = pd.cut(sub["overhead_amt_ratio_60d"], [-0.01, 0.50, 0.80, 1.01], labels=["<50%", "50-80%", ">=80%"])
        sub["oht20_g"] = pd.cut(sub["overhead_turn_20d"], [-0.01, 0.8, 1.5, 999], labels=["<0.8x", "0.8-1.5x", ">=1.5x"])

        periods = [
            ("IS_2021_2024", sub[sub["buy_date"] < "2025-01-01"]),
            ("OOS_2025_2026", sub[sub["buy_date"] >= "2025-01-01"]),
            ("ALL_2021_2026", sub),
        ]
        pairs = [
            ("dd20_g", "ru20_g", "dd20_hl x runup_20d_hl"),
            ("dd20_g", "zt20_g", "dd20_hl x zt_cnt_20d"),
            ("dd60_g", "oh60_g", "dd60_hl x overhead_amt_ratio_60d"),
            ("dd20_g", "oht20_g", "dd20_hl x overhead_turn_20d"),
        ]
        for pname, d in periods:
            for c1, c2, lbl in pairs:
                for v1 in d[c1].cat.categories:
                    for v2 in d[c2].cat.categories:
                        m = ((d[c1] == v1) & (d[c2] == v2)).to_numpy(bool)
                        met = _calc_metrics(d.loc[m, "net_ret_080"].to_numpy(float), d.loc[m, "net_ret_120"].to_numpy(float), None)
                        rows.append({
                            "strategy_id": sid, "period": pname, "interaction": lbl,
                            "dim1": str(v1), "dim2": str(v2), **met,
                        })
    return pd.DataFrame(rows)


def _eval_rule(
    d: pd.DataFrame, thr: float, fn: Callable[[pd.Series], float], is_hard: bool = False,
) -> tuple[pd.Series, pd.Series]:
    pen = d.apply(fn, axis=1).astype(float)
    if is_hard:
        kept = pen == 0.0
    else:
        kept = (d["orig_score"] + pen) >= thr
    return pen, kept


def run_penalty_ablation(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Rules designed from IS (2021..2024) structure
    rules_1to2: list[tuple[str, bool, Callable[[pd.Series], float]]] = [
        ("1to2_HardCut_dd20_lt25", True, lambda r: -999.0 if r["dd20_hl"] < -0.25 else 0.0),
        ("1to2_HardCut_dd60_lt25", True, lambda r: -999.0 if r["dd60_hl"] < -0.25 else 0.0),
        ("1to2_HardCut_dd20_lt35", True, lambda r: -999.0 if r["dd20_hl"] < -0.35 else 0.0),
        ("1to2_HardCut_dd20_lt25_and_ru25", True, lambda r: -999.0 if (r["dd20_hl"] < -0.25 and (r["runup_20d_hl"] >= 0.25 or r["zt_cnt_20d"] >= 2)) else 0.0),
        # Nonlinear A: mild stepped deduction preserving golden -25..-18%
        ("1to2_Nonlin_A_Stepped20", False, lambda r: (
            -50.0 if r["dd20_hl"] < -0.35 else (
                (-25.0 if (r["runup_20d_hl"] >= 0.25 or r["zt_cnt_20d"] >= 2 or r["overhead_amt_ratio_20d"] >= 0.85) else -12.0)
                if r["dd20_hl"] < -0.25 else 0.0
            )
        )),
        # Nonlinear B: Reclaim mis-allocated sc_dd20(+32)/sc_nshape(+22)/sc_dd60(+18) past -25% cliff
        ("1to2_Nonlin_B_ReclaimDual", False, lambda r: (
            0.0 if (-0.25 <= r["dd20_hl"] <= -0.18 and r["dd60_hl"] >= -0.35) else (
                (-55.0 if r["dd20_hl"] < -0.35 else (-28.0 if r["dd20_hl"] < -0.25 else 0.0))
                + (-18.0 if (r["dd60_hl"] < -0.35 and r["overhead_amt_ratio_60d"] >= 0.70) else (-10.0 if (r["dd60_hl"] < -0.25 and r["overhead_amt_ratio_60d"] >= 0.70) else 0.0))
            )
        )),
        # Nonlinear C: Pure dd20+dd60 stepped (no runup/oh condition, cleanest 4-param form)
        ("1to2_Nonlin_C_PureDD", False, lambda r: (
            (-45.0 if r["dd20_hl"] < -0.35 else (-20.0 if r["dd20_hl"] < -0.25 else 0.0))
            + (-15.0 if r["dd60_hl"] < -0.35 else (-8.0 if r["dd60_hl"] < -0.25 else 0.0))
        )),
        # Nonlinear D: Stronger reclaim (-35 / -60 on dd20, -15 / -25 on dd60)
        ("1to2_Nonlin_D_StrongReclaim", False, lambda r: (
            0.0 if (-0.25 <= r["dd20_hl"] <= -0.18 and r["dd60_hl"] >= -0.35) else (
                (-60.0 if r["dd20_hl"] < -0.35 else (-35.0 if r["dd20_hl"] < -0.25 else 0.0))
                + (-25.0 if r["dd60_hl"] < -0.35 else (-15.0 if r["dd60_hl"] < -0.25 else 0.0))
            )
        )),
    ]

    rules_2to3: list[tuple[str, bool, Callable[[pd.Series], float]]] = [
        ("2to3_HardCut_dd20_lt25", True, lambda r: -999.0 if r["dd20_hl"] < -0.25 else 0.0),
        ("2to3_HardCut_dd60_lt25", True, lambda r: -999.0 if r["dd60_hl"] < -0.25 else 0.0),
        ("2to3_Nonlin_A_Stepped", False, lambda r: (
            -10.0 if r["dd20_hl"] < -0.35 else (-5.0 if r["dd20_hl"] < -0.25 else 0.0)
        )),
        ("2to3_Nonlin_B_WithOverhead", False, lambda r: (
            (-8.0 if r["dd20_hl"] < -0.35 else (-5.0 if r["dd20_hl"] < -0.25 else 0.0))
            + (-3.0 if (r["dd60_hl"] < -0.25 and r["overhead_amt_ratio_60d"] >= 0.75) else 0.0)
        )),
        ("2to3_Nonlin_C_CondTrap", False, lambda r: (
            -6.0 if (r["dd20_hl"] < -0.25 and (r["runup_20d_hl"] >= 0.25 or r["overhead_turn_20d"] >= 1.0)) else 0.0
        )),
    ]

    ab_rows: list[dict[str, Any]] = []
    push_rows: list[dict[str, Any]] = []

    for sid, thr, rules in [("s_1to2", 304.8, rules_1to2), ("s_2to3", 90.0, rules_2to3)]:
        sub = df[df["strategy_id"] == sid].copy()
        for rname, is_hard, fn in rules:
            pen, kept = _eval_rule(sub, thr, fn, is_hard=is_hard)
            sub_r = sub.copy()
            sub_r["pen"] = pen
            sub_r["kept"] = kept
            # Record pushed-out trades
            pushed_all = sub_r[~sub_r["kept"]]
            for pr in pushed_all.itertuples(index=False):
                push_rows.append({
                    "strategy_id": sid, "rule": rname, "buy_date": pr.buy_date,
                    "period": "IS" if pr.buy_date < "2025-01-01" else "OOS",
                    "code6": pr.code6, "name": pr.name,
                    "orig_score": pr.orig_score, "pen": pr.pen, "new_score": pr.orig_score + pr.pen,
                    "net_ret_080_pct": round(pr.net_ret_080 * 100, 2),
                    "dd20_hl_pct": round(pr.dd20_hl * 100, 1), "dd60_hl_pct": round(pr.dd60_hl * 100, 1),
                    "runup_20d_hl_pct": round(pr.runup_20d_hl * 100, 1),
                    "oh_ratio_20d_pct": round(pr.overhead_amt_ratio_20d * 100, 1),
                    "oh_turn_20d": round(pr.overhead_turn_20d, 2),
                })

            for pname, pm in [
                ("IS_2021_2024", sub_r["buy_date"] < "2025-01-01"),
                ("OOS_2025_2026", sub_r["buy_date"] >= "2025-01-01"),
                ("OOS_2026_ONLY", sub_r["buy_date"] >= "2026-01-01"),
                ("ALL_2021_2026", pd.Series(True, index=sub_r.index)),
            ]:
                d = sub_r[pm]
                b_met = _calc_metrics(d["net_ret_080"].to_numpy(float), d["net_ret_120"].to_numpy(float))
                k_df = d[d["kept"]]
                p_df = d[~d["kept"]]
                k_met = _calc_metrics(k_df["net_ret_080"].to_numpy(float), k_df["net_ret_120"].to_numpy(float))
                p_met = _calc_metrics(p_df["net_ret_080"].to_numpy(float), p_df["net_ret_120"].to_numpy(float))
                diff_m80 = round(k_met["mean_80bps_pct"] - b_met["mean_80bps_pct"], 2) if (pd.notna(k_met["mean_80bps_pct"]) and pd.notna(b_met["mean_80bps_pct"])) else np.nan
                kept_vs_push = round(k_met["mean_80bps_pct"] - p_met["mean_80bps_pct"], 2) if (pd.notna(k_met["mean_80bps_pct"]) and pd.notna(p_met["mean_80bps_pct"])) else np.nan
                ab_rows.append({
                    "strategy_id": sid, "rule": rname, "period": pname,
                    "base_N": b_met["N"], "base_WR": b_met["WR_pct"], "base_m80": b_met["mean_80bps_pct"],
                    "kept_N": k_met["N"], "kept_WR": k_met["WR_pct"], "kept_m80": k_met["mean_80bps_pct"], "kept_m120": k_met["mean_120bps_pct"], "kept_L5": k_met["L5_pct"], "kept_L8": k_met["L8_pct"],
                    "push_N": p_met["N"], "push_WR": p_met["WR_pct"], "push_m80": p_met["mean_80bps_pct"], "push_med80": p_met["median_80bps_pct"], "push_L5": p_met["L5_pct"],
                    "delta_kept_vs_base_m80": diff_m80,
                    "spread_kept_minus_push_m80": kept_vs_push,
                })
    return pd.DataFrame(ab_rows), pd.DataFrame(push_rows)


def main() -> None:
    df = pd.read_parquet(RD_OUT / "s61_overhead_features_all.parquet")
    bins_df = build_five_bin_tables(df)
    bins_df.to_csv(W1_OUT / "overhead_bins_1to2_2to3_is_oos.csv", index=False)

    int_df = build_2d_interactions(df)
    int_df.to_csv(W1_OUT / "overhead_2d_interactions_is_oos.csv", index=False)

    ab_df, push_df = run_penalty_ablation(df)
    ab_df.to_csv(W1_OUT / "nonlinear_penalty_ablation_1to2_2to3.csv", index=False)
    push_df.to_csv(W1_OUT / "pushed_out_trades_detail.csv", index=False)

    print("=== Penalty Ablation Summary (IS vs OOS vs 2026) ===")
    for sid in ("s_1to2", "s_2to3"):
        print(f"\n--- {sid} ---")
        sub = ab_df[(ab_df["strategy_id"] == sid) & (ab_df["period"].isin(["IS_2021_2024", "OOS_2025_2026", "OOS_2026_ONLY"]))]
        cols = ["rule", "period", "base_N", "base_WR", "base_m80", "kept_N", "kept_WR", "kept_m80", "push_N", "push_WR", "push_m80", "spread_kept_minus_push_m80"]
        print(sub[cols].to_string(index=False))


if __name__ == "__main__":
    main()
