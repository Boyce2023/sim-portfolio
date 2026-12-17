#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_analyze_per_strategy_and_confounders.py — Full 14-strategy prior-surge stats, Scenarios A/B/C & confounders."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

CUR = Path(__file__).resolve().parent
IN_PQ = CUR / "unified_trades_with_prior_surge.parquet"

PERM_STRATS = [
    "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong", "s_fangong_legs",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12", "s_abn12_ge13T",
]
TRANS_STRATS = [
    ("s_5ban", "2026-07-01", "Active_2607+"),
    ("s_duli_20cm", "2026-07-01", "Active_2607+"),
    ("s_duli_20cm_nosw", "2026-07-01", "Active_2607+_NoSw"),
    ("s_duli_kayidong", "2026-10-01", "Active_2610+"),
    ("s_duli_4b", "2026-10-01", "Active_2610+"),
]


def calc_stats(sub: pd.DataFrame) -> dict[str, Any]:
    n = int(len(sub))
    if n == 0:
        return {
            "N": 0, "WR_080%": np.nan, "WR_120%": np.nan,
            "avg_080%": np.nan, "avg_120%": np.nan, "med_080%": np.nan, "med_120%": np.nan,
            "plr_080": np.nan, "plr_120": np.nan,
            "loss_le5_120%": np.nan, "loss_le8_120%": np.nan,
            "exTop1_avg_120%": np.nan, "small_sample": True,
        }
    r80 = sub["net_ret_080"].to_numpy(float) * 100.0
    r120 = sub["net_ret_120"].to_numpy(float) * 100.0

    def _plr(arr: np.ndarray) -> float:
        w = arr[arr > 0]
        l = arr[arr <= 0]
        if len(w) == 0 or len(l) == 0:
            return np.inf if (len(w) > 0 and len(l) == 0) else 0.0
        al = abs(float(np.mean(l)))
        return float(np.mean(w)) / al if al > 1e-9 else np.inf

    if n > 1:
        ex1 = float(np.mean(np.delete(r120, int(np.argmax(r120)))))
    else:
        ex1 = float(r120[0])

    return {
        "N": n,
        "WR_080%": round(float(np.mean(r80 > 0) * 100.0), 2),
        "WR_120%": round(float(np.mean(r120 > 0) * 100.0), 2),
        "avg_080%": round(float(np.mean(r80)), 3),
        "avg_120%": round(float(np.mean(r120)), 3),
        "med_080%": round(float(np.median(r80)), 3),
        "med_120%": round(float(np.median(r120)), 3),
        "plr_080": round(_plr(r80), 3),
        "plr_120": round(_plr(r120), 3),
        "loss_le5_120%": round(float(np.mean(r120 <= -5.0) * 100.0), 2),
        "loss_le8_120%": round(float(np.mean(r120 <= -8.0) * 100.0), 2),
        "exTop1_avg_120%": round(ex1, 3),
        "small_sample": bool(n < 15),
    }


def compare_vs_ref(grp: pd.DataFrame, ref: pd.DataFrame) -> tuple[float, float, float, float]:
    if len(grp) < 2 or len(ref) < 2:
        d_avg = (float(grp["net_ret_120"].mean()) - float(ref["net_ret_120"].mean())) * 100.0 if (len(grp) > 0 and len(ref) > 0) else np.nan
        d_wr = (float((grp["net_ret_120"] > 0).mean()) - float((ref["net_ret_120"] > 0).mean())) * 100.0 if (len(grp) > 0 and len(ref) > 0) else np.nan
        return round(d_avg, 3) if pd.notna(d_avg) else np.nan, round(d_wr, 2) if pd.notna(d_wr) else np.nan, np.nan, np.nan
    a = grp["net_ret_120"].to_numpy(float) * 100.0
    b = ref["net_ret_120"].to_numpy(float) * 100.0
    d_avg = round(float(np.mean(a) - np.mean(b)), 3)
    d_wr = round(float((np.mean(a > 0) - np.mean(b > 0)) * 100.0), 2)
    _, wp = stats.ttest_ind(a, b, equal_var=False)
    try:
        _, mp = stats.mannwhitneyu(a, b, alternative="two-sided")
    except Exception:
        mp = np.nan
    return d_avg, d_wr, round(float(wp), 4), round(float(mp), 4)


def run_bucket_suite(df_sub: pd.DataFrame, sid: str, period: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if df_sub.empty:
        return rows

    base_st = calc_stats(df_sub)
    rows.append({
        "strategy_id": sid, "period": period, "dim": "BASE", "bucket": "ALL",
        "diff_avg120_pp": 0.0, "diff_wr120_pp": 0.0, "welch_p": np.nan, "mw_p": np.nan, **base_st,
    })

    def _add_split(dim: str, labels_masks: list[tuple[str, pd.Series]], ref_mask: pd.Series | None = None) -> None:
        ref_df = df_sub[ref_mask] if ref_mask is not None else None
        for bkt, m in labels_masks:
            g = df_sub[m]
            cmp_df = ref_df if (ref_df is not None and not ref_df.equals(g)) else df_sub[~m]
            d_avg, d_wr, wp, mp = compare_vs_ref(g, cmp_df)
            rows.append({
                "strategy_id": sid, "period": period, "dim": dim, "bucket": bkt,
                "diff_avg120_pp": d_avg, "diff_wr120_pp": d_wr, "welch_p": wp, "mw_p": mp,
                **calc_stats(g),
            })

    # 1. Runup buckets & binary thresholds for W in {20, 15, 10} + std20_ex_wave + HL20
    for col, dim in [
        ("prior_max_runup_20d", "runup_20d"),
        ("prior_max_runup_15d", "runup_15d"),
        ("prior_max_runup_10d", "runup_10d"),
        ("std20_ex_wave_runup", "std20_ex_wave"),
        ("prior_max_runup_hl_20d", "runup_hl_20d"),
    ]:
        s = df_sub[col]
        _add_split(
            f"{dim}_4bkt",
            [
                ("0_15%", s < 0.15),
                ("15_30%", (s >= 0.15) & (s < 0.30)),
                ("30_50%", (s >= 0.30) & (s < 0.50)),
                ("ge50%", s >= 0.50),
            ],
            ref_mask=(s < 0.15),
        )
        for thr, tlbl in [(0.20, "20"), (0.30, "30"), (0.40, "40"), (0.50, "50")]:
            _add_split(f"{dim}_ge{tlbl}", [(f"lt{tlbl}%", s < thr), (f"ge{tlbl}%", s >= thr)])

    # 2. Prior ZT streak buckets for W in {20, 15, 10}
    for col, dim in [
        ("prior_max_streak_20d", "streak_20d"),
        ("prior_max_streak_15d", "streak_15d"),
        ("prior_max_streak_10d", "streak_10d"),
    ]:
        s = df_sub[col]
        _add_split(
            f"{dim}_4bkt",
            [("0板", s == 0), ("1板", s == 1), ("2连板", s == 2), ("ge3连板", s >= 3)],
            ref_mask=(s == 0),
        )
        _add_split(f"{dim}_ge1", [("0板", s == 0), ("ge1板", s >= 1)])
        _add_split(f"{dim}_ge2", [("le1板", s <= 1), ("ge2连板", s >= 2)])

    # 3. Prior ZT count in 20d
    zc = df_sub["prior_zt_cnt_20d"]
    _add_split("zt_cnt_20d", [("0次", zc == 0), ("1次", zc == 1), ("2次", zc == 2), ("ge3次", zc >= 3)], ref_mask=(zc == 0))

    # 4. Prior wave retracement given runup_20d >= 30%
    m30 = df_sub["prior_max_runup_20d"] >= 0.30
    _add_split(
        "runup30_retrace_dd15",
        [
            ("平底<30%", ~m30),
            ("大涨留高平台(dd>-15%)", m30 & (df_sub["prior_peak_dd_20d"] > -0.15)),
            ("大涨深幅洗回(dd<=-15%)", m30 & (df_sub["prior_peak_dd_20d"] <= -0.15)),
        ],
        ref_mask=(~m30),
    )
    _add_split(
        "runup30_retrace_ratio",
        [
            ("平底<30%", ~m30),
            ("大涨强承接(回吐<50%)", m30 & (df_sub["prior_retrace_ratio_20d"] < 0.50)),
            ("大涨深洗回原点(回吐>=50%)", m30 & (df_sub["prior_retrace_ratio_20d"] >= 0.50)),
        ],
        ref_mask=(~m30),
    )
    return rows


def run_confounder_analysis(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    # Analyze on ALL permanent strategies pooled (excluding s_fangong basket & s_abn12 dup) + individual key strategies
    pools = [
        ("ALL_PERM_MAIN", df[(~df["is_transient"]) & (~df["strategy_id"].isin(["s_fangong", "s_fangong_legs", "s_abn12_ge13T"]))]),
        ("GROUP_20CM_MAIN3", df[df["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"])]),
        ("GROUP_CONSEC_LIANBAN", df[df["strategy_id"].isin(["s_2to3", "s_3to4", "s_4to5"])]),
    ]
    for sid in ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12"]:
        pools.append((sid, df[df["strategy_id"] == sid]))

    for pname, sub in pools:
        if sub.empty:
            continue
        controls = [
            ("abn_space", [("AbnTight(<=35%)", sub["min_abn_space_sig"] <= 35.0), ("AbnAmple(>35%)", sub["min_abn_space_sig"] > 35.0)]),
            ("pos250", [("LowPos(<0.50)", sub["pos250_ws"] < 0.50), ("HighPos(>=0.50)", sub["pos250_ws"] >= 0.50)]),
            ("dd250", [("DeepDD(<=-25%)", sub["dd250_ws"] <= -0.25), ("NearHigh(>-25%)", sub["dd250_ws"] > -0.25)]),
            ("mkt_vol", [("Mkt<1.3T", sub["mkt_t1_T"] < 1.3), ("Mkt>=1.3T", sub["mkt_t1_T"] >= 1.3)]),
        ]
        for c_name, strata in controls:
            for s_lbl, sm in strata:
                for test_name, tm in [
                    ("runup20>=30%", sub["prior_max_runup_20d"] >= 0.30),
                    ("runup20>=50%", sub["prior_max_runup_20d"] >= 0.50),
                    ("streak20>=2", sub["prior_max_streak_20d"] >= 2),
                ]:
                    g_hi = sub[sm & tm]
                    g_lo = sub[sm & (~tm)]
                    d_avg, d_wr, wp, mp = compare_vs_ref(g_hi, g_lo)
                    st_hi = calc_stats(g_hi)
                    st_lo = calc_stats(g_lo)
                    rows.append({
                        "pool": pname, "control": c_name, "stratum": s_lbl, "factor": test_name,
                        "N_lo": st_lo["N"], "WR120_lo%": st_lo["WR_120%"], "avg120_lo%": st_lo["avg_120%"],
                        "N_hi": st_hi["N"], "WR120_hi%": st_hi["WR_120%"], "avg120_hi%": st_hi["avg_120%"],
                        "loss8_lo%": st_lo["loss_le8_120%"], "loss8_hi%": st_hi["loss_le8_120%"],
                        "diff_avg120_pp": d_avg, "diff_wr120_pp": d_wr, "welch_p": wp, "mw_p": mp,
                    })
    return pd.DataFrame(rows)


def run_scenarios_abc(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def _emit(sc_id: str, sub_lbl: str, g: pd.DataFrame, ref: pd.DataFrame) -> None:
        d_avg, d_wr, wp, mp = compare_vs_ref(g, ref)
        rows.append({
            "scenario": sc_id, "sub_group": sub_lbl,
            "diff_avg120_pp": d_avg, "diff_wr120_pp": d_wr, "welch_p": wp, "mw_p": mp,
            **calc_stats(g),
        })

    # Scenario A: 20cm (L4, L2, L1, Pooled Main3, and transient duli_20cm active)
    for lbl, sub in [
        ("20cm_Main3_5Y", df[df["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"])]),
        ("20cm_Main3_3Y(24-26)", df[df["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]) & (df["buy_date"] >= "2024-01-01")]),
        ("20cm_Main3_2026", df[df["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]) & (df["buy_date"] >= "2026-01-01")]),
        ("s_20cm_l4_v11_5Y", df[df["strategy_id"] == "s_20cm_l4_v11"]),
        ("s_20cm_l2_inst_5Y", df[df["strategy_id"] == "s_20cm_l2_inst"]),
        ("s_20cm_l1_lowopen_5Y", df[df["strategy_id"] == "s_20cm_l1_lowopen"]),
        ("s_duli_20cm_2607+", df[(df["strategy_id"] == "s_duli_20cm") & df["in_active_window"]]),
        ("s_duli_20cm_2026ref", df[df["strategy_id"] == "s_duli_20cm"]),
    ]:
        ref = sub[sub["prior_max_runup_20d"] < 0.30]
        _emit("A_20cm_Pullback", f"{lbl}|<30%(Base)", ref, ref)
        _emit("A_20cm_Pullback", f"{lbl}|30-50%", sub[(sub["prior_max_runup_20d"] >= 0.30) & (sub["prior_max_runup_20d"] < 0.50)], ref)
        _emit("A_20cm_Pullback", f"{lbl}|>=50%(全)", sub[sub["prior_max_runup_20d"] >= 0.50], ref)
        _emit("A_20cm_Pullback", f"{lbl}|>=50%且跌>=15%", sub[(sub["prior_max_runup_20d"] >= 0.50) & (sub["prior_peak_dd_20d"] <= -0.15)], ref)
        _emit("A_20cm_Pullback", f"{lbl}|>=50%且高位<15%", sub[(sub["prior_max_runup_20d"] >= 0.50) & (sub["prior_peak_dd_20d"] > -0.15)], ref)
        _emit("A_20cm_Pullback", f"{lbl}|>=30%且跌>=15%", sub[(sub["prior_max_runup_20d"] >= 0.30) & (sub["prior_peak_dd_20d"] <= -0.15)], ref)

    # Scenario B: Mid-high consecutive boards (4to5, 3to4, 2to3, pooled, plus s_5ban 2607+ and s_duli_4b 2610+)
    for lbl, sub in [
        ("Consec_2to5_5Y", df[df["strategy_id"].isin(["s_2to3", "s_3to4", "s_4to5"])]),
        ("Consec_2to5_3Y", df[df["strategy_id"].isin(["s_2to3", "s_3to4", "s_4to5"]) & (df["buy_date"] >= "2024-01-01")]),
        ("Consec_2to5_2026", df[df["strategy_id"].isin(["s_2to3", "s_3to4", "s_4to5"]) & (df["buy_date"] >= "2026-01-01")]),
        ("s_4to5_5Y", df[df["strategy_id"] == "s_4to5"]),
        ("s_3to4_5Y", df[df["strategy_id"] == "s_3to4"]),
        ("s_2to3_5Y", df[df["strategy_id"] == "s_2to3"]),
        ("s_5ban_2607+", df[(df["strategy_id"] == "s_5ban") & df["in_active_window"]]),
        ("s_duli_4b_2610+", df[(df["strategy_id"] == "s_duli_4b") & df["in_active_window"]]),
    ]:
        ref = sub[sub["prior_max_streak_20d"] == 0]
        _emit("B_Consec_PreWave", f"{lbl}|前20d无板(0板)", ref, ref)
        _emit("B_Consec_PreWave", f"{lbl}|前20d=1板", sub[sub["prior_max_streak_20d"] == 1], ref)
        _emit("B_Consec_PreWave", f"{lbl}|前20d>=2连板", sub[sub["prior_max_streak_20d"] >= 2], ref)
        _emit("B_Consec_PreWave", f"{lbl}|前15d>=2连板", sub[sub["prior_max_streak_15d"] >= 2], ref)
        _emit("B_Consec_PreWave", f"{lbl}|前20d>=2板且休<=5d", sub[(sub["prior_max_streak_20d"] >= 2) & (sub["prior_days_since_last_zt"] <= 5)], ref)
        _emit("B_Consec_PreWave", f"{lbl}|前20d>=2板且休>5d", sub[(sub["prior_max_streak_20d"] >= 2) & (sub["prior_days_since_last_zt"] > 5)], ref)

    # Scenario C: 1to2 after prior 3-4 board pullback
    for lbl, sub in [
        ("s_1to2_5Y", df[df["strategy_id"] == "s_1to2"]),
        ("s_1to2_3Y", df[(df["strategy_id"] == "s_1to2") & (df["buy_date"] >= "2024-01-01")]),
        ("s_1to2_2026", df[(df["strategy_id"] == "s_1to2") & (df["buy_date"] >= "2026-01-01")]),
    ]:
        ref = sub[sub["prior_max_streak_20d"] == 0]
        _emit("C_1to2_AfterBigWave", f"{lbl}|前20d=0板(净启动)", ref, ref)
        _emit("C_1to2_AfterBigWave", f"{lbl}|前20d=1板", sub[sub["prior_max_streak_20d"] == 1], ref)
        _emit("C_1to2_AfterBigWave", f"{lbl}|前20d=2连板", sub[sub["prior_max_streak_20d"] == 2], ref)
        _emit("C_1to2_AfterBigWave", f"{lbl}|前20d>=3连板", sub[sub["prior_max_streak_20d"] >= 3], ref)
        _emit("C_1to2_AfterBigWave", f"{lbl}|前20d>=2连板", sub[sub["prior_max_streak_20d"] >= 2], ref)
        _emit("C_1to2_AfterBigWave", f"{lbl}|前20d>=3板且深洗(dd<=-15%)", sub[(sub["prior_max_streak_20d"] >= 3) & (sub["prior_peak_dd_20d"] <= -0.15)], ref)
        _emit("C_1to2_AfterBigWave", f"{lbl}|前20d>=3板且未深洗(dd>-15%)", sub[(sub["prior_max_streak_20d"] >= 3) & (sub["prior_peak_dd_20d"] > -0.15)], ref)

    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(IN_PQ)
    all_rows: list[dict[str, Any]] = []

    # 1. Permanent strategies across 4 windows
    perm_windows = [
        ("5Y_21_26", "2021-01-01", "2026-12-31"),
        ("3Y_24_26", "2024-01-01", "2026-12-31"),
        ("2026_All", "2026-01-01", "2026-12-31"),
        ("2026H2", "2026-07-01", "2026-12-31"),
    ]
    for sid in PERM_STRATS:
        d_s = df[df["strategy_id"] == sid]
        for wlbl, lo, hi in perm_windows:
            sub = d_s[(d_s["buy_date"] >= lo) & (d_s["buy_date"] <= hi)]
            all_rows.extend(run_bucket_suite(sub, sid, wlbl))

    # 2. Transient strategies STRICTLY in active window + 2026 reference ONLY (NO 5Y/M2!)
    for sid, act_lo, act_lbl in TRANS_STRATS:
        d_s = df[df["strategy_id"] == sid]
        sub_act = d_s[(d_s["buy_date"] >= act_lo) & d_s["in_active_window"]]
        all_rows.extend(run_bucket_suite(sub_act, sid, act_lbl))
        sub_26ref = d_s[d_s["buy_date"] >= "2026-01-01"]
        if len(sub_26ref) > len(sub_act):
            all_rows.extend(run_bucket_suite(sub_26ref, sid, "2026_Full_Ref"))

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(CUR / "per_strategy_prior_surge_stats.csv", index=False)

    conf_df = run_confounder_analysis(df)
    conf_df.to_csv(CUR / "confounder_stratified_stats.csv", index=False)

    abc_df = run_scenarios_abc(df)
    abc_df.to_csv(CUR / "scenarios_abc_stats.csv", index=False)

    print(f"[Step 2 DONE in {time.time()-t0:.1f}s] stats_rows={len(res_df)}, conf_rows={len(conf_df)}, abc_rows={len(abc_df)}")


if __name__ == "__main__":
    main()
