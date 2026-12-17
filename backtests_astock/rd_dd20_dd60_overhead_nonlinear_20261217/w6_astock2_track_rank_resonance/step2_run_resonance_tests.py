#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_resonance_tests.py — Run D15 resonance tests across Mother Pools A, B, C."""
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
CACHE_DIR = CUR / "_cache"

WINDOWS = [
    ("2Y_2025_2026", "2025-01-01", "2026-12-15"),
    ("2026_ONLY", "2026-01-01", "2026-12-15"),
    ("2026_H2", "2026-07-01", "2026-12-15"),
]


def calc_d15_metrics(
    sub: pd.DataFrame,
    comp: pd.DataFrame | None = None,
    ret080_col: str = "net_ret_080",
    ret120_col: str = "net_ret_120",
    hs_col: str = "hs300_ret",
) -> dict[str, Any]:
    n = len(sub)
    if n == 0:
        return {
            "N": 0, "N_days": 0, "next_zt_pct": np.nan, "broken_zt_pct": np.nan,
            "WR_080_pct": np.nan, "WR_120_pct": np.nan,
            "mean_080_pct": np.nan, "mean_120_pct": np.nan,
            "daily_ew_080_pct": np.nan, "daily_ew_120_pct": np.nan,
            "hs300_ew_pct": np.nan, "excess_080_pp": np.nan, "excess_120_pp": np.nan,
            "payoff_080": np.nan, "pf_080": np.nan, "L5_080_pct": np.nan, "L8_080_pct": np.nan,
            "p_welch": np.nan, "p_mwu": np.nan, "p_daily_welch": np.nan,
        }

    r80 = sub[ret080_col].to_numpy(float)
    r120 = sub[ret120_col].to_numpy(float)
    wins = r80[r80 > 0]
    losses = r80[r80 <= 0]
    payoff = float(np.mean(wins) / abs(np.mean(losses))) if (len(wins) > 0 and len(losses) > 0 and abs(np.mean(losses)) > 1e-12) else (99.0 if len(losses) == 0 else 0.0)
    pf = float(np.sum(wins) / abs(np.sum(losses))) if (len(losses) > 0 and abs(np.sum(losses)) > 1e-12) else (99.0 if len(wins) > 0 else 0.0)

    grp = sub.groupby("buy_date", sort=False).agg(
        d80=(ret080_col, "mean"),
        d120=(ret120_col, "mean"),
        dhs=(hs_col, "mean"),
    )
    ew80 = float(grp["d80"].mean() * 100.0)
    ew120 = float(grp["d120"].mean() * 100.0)
    hs_ew = float(grp["dhs"].mean() * 100.0)

    next_zt = float(sub["sealed_zt_t1"].mean() * 100.0) if "sealed_zt_t1" in sub.columns else np.nan
    brk_zt = float(sub["broken_zt_t1"].mean() * 100.0) if "broken_zt_t1" in sub.columns else np.nan

    pw = pm = pdw = np.nan
    if comp is not None and len(comp) >= 2 and n >= 2:
        c80 = comp[ret080_col].to_numpy(float)
        try:
            _, pw = stats.ttest_ind(r80, c80, equal_var=False)
            _, pm = stats.mannwhitneyu(r80, c80, alternative="two-sided")
        except Exception:
            pass
        c_grp = comp.groupby("buy_date", sort=False)[ret080_col].mean().to_numpy(float)
        s_grp = grp["d80"].to_numpy(float)
        if len(s_grp) >= 2 and len(c_grp) >= 2:
            try:
                _, pdw = stats.ttest_ind(s_grp, c_grp, equal_var=False)
            except Exception:
                pass

    return {
        "N": int(n),
        "N_days": int(len(grp)),
        "next_zt_pct": round(next_zt, 2) if pd.notna(next_zt) else np.nan,
        "broken_zt_pct": round(brk_zt, 2) if pd.notna(brk_zt) else np.nan,
        "WR_080_pct": round(float((r80 > 0).mean() * 100.0), 2),
        "WR_120_pct": round(float((r120 > 0).mean() * 100.0), 2),
        "mean_080_pct": round(float(np.mean(r80) * 100.0), 2),
        "mean_120_pct": round(float(np.mean(r120) * 100.0), 2),
        "daily_ew_080_pct": round(ew80, 2),
        "daily_ew_120_pct": round(ew120, 2),
        "hs300_ew_pct": round(hs_ew, 2),
        "excess_080_pp": round(ew80 - hs_ew, 2),
        "excess_120_pp": round(ew120 - hs_ew, 2),
        "payoff_080": round(payoff, 2) if np.isfinite(payoff) else 99.0,
        "pf_080": round(pf, 2) if np.isfinite(pf) else 99.0,
        "L5_080_pct": round(float((r80 <= -0.05).mean() * 100.0), 2),
        "L8_080_pct": round(float((r80 <= -0.08).mean() * 100.0), 2),
        "p_welch": round(float(pw), 4) if pd.notna(pw) else np.nan,
        "p_mwu": round(float(pm), 4) if pd.notna(pm) else np.nan,
        "p_daily_welch": round(float(pdw), 4) if pd.notna(pdw) else np.nan,
    }


def run_mother_a(bare: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pools = ["bare_ALL", "bare_1to2", "bare_2to3", "bare_3to4", "bare_4to5", "bare_20cm_1b"]
    rank_specs = [
        ("ALL_POOL", lambda d: pd.Series(True, index=d.index)),
        ("in_l3", lambda d: d["in_l3"].astype(bool)),
        ("not_in_l3", lambda d: ~d["in_l3"].astype(bool)),
        ("ai_r1", lambda d: d["ai_r1"].astype(bool)),
        ("ai_top2", lambda d: d["ai_top2"].astype(bool)),
        ("ai_top3", lambda d: d["ai_top3"].astype(bool)),
        ("ai_unranked_inL3", lambda d: d["in_l3"].astype(bool) & (~d["ai_top3"].astype(bool)) & (~d["ai_avoid"].astype(bool))),
        ("ai_avoid", lambda d: d["ai_avoid"].astype(bool)),
        ("ai_l1_r1", lambda d: d["ai_l1_r1"].astype(bool)),
        ("ai_l1_top2", lambda d: d["ai_l1_top2"].astype(bool)),
        ("ai_l1_top3", lambda d: d["ai_l1_top3"].astype(bool)),
        ("tab_r1", lambda d: d["tab_r1"].astype(bool)),
        ("tab_top2", lambda d: d["tab_top2"].astype(bool)),
        ("tab_top3", lambda d: d["tab_top3"].astype(bool)),
        ("tab_top5", lambda d: d["tab_top5"].astype(bool)),
        ("tabA_top5", lambda d: d["tabA_top5"].astype(bool)),
        ("tabB_top5", lambda d: d["tabB_top5"].astype(bool)),
    ]
    trans_specs = [
        ("ai_r1_tech", lambda d: d["ai_r1_tech"].astype(bool)),
        ("ai_r1_nontech", lambda d: d["ai_r1_nontech"].astype(bool)),
        ("ai_top3_tech", lambda d: d["ai_top3_tech"].astype(bool)),
        ("ai_top3_nontech", lambda d: d["ai_top3_nontech"].astype(bool)),
        ("R2_to_R1", lambda d: d["R2_to_R1"].astype(bool)),
        ("R2_to_R1_L1", lambda d: d["R2_to_R1_L1"].astype(bool)),
        ("consec_r1_2d", lambda d: d["consec_r1_2d"].astype(bool)),
        ("consec_top2_2d", lambda d: d["consec_top2_2d"].astype(bool)),
        ("consec_top2_2d_L1", lambda d: d["consec_top2_2d_L1"].astype(bool)),
        ("d1_first_top2", lambda d: d["d1_first_top2"].astype(bool)),
        ("d2_exact_top2", lambda d: d["d2_exact_top2"].astype(bool)),
        ("d3_plus_top2", lambda d: d["d3_plus_top2"].astype(bool)),
        ("cnt4_ge3_top2", lambda d: d["cnt4_ge3_top2"].astype(bool)),
        ("new_r1", lambda d: d["new_r1"].astype(bool)),
        ("climb_into_top2_ai", lambda d: d["climb_into_top2_ai"].astype(bool)),
        ("tab_R2_to_R1", lambda d: d["tab_R2_to_R1"].astype(bool)),
        ("tab_climb_35_to_top2", lambda d: d["tab_climb_35_to_top2"].astype(bool)),
        ("tab_consec_top2_2d", lambda d: d["tab_consec_top2_2d"].astype(bool)),
    ]

    def _eval_specs(specs_list: list[tuple[str, Any]], include_t2: bool = False) -> pd.DataFrame:
        out = []
        for pname in pools:
            dp = bare if pname == "bare_ALL" else bare[bare["pool"] == pname]
            for wname, lo, hi in WINDOWS:
                dw = dp[(dp["buy_date"] >= lo) & (dp["buy_date"] <= hi)]
                dw_l3 = dw[dw["in_l3"].astype(bool)]
                for tag, fn in specs_list:
                    m = fn(dw).to_numpy(bool)
                    sub = dw[m]
                    if tag in ("ALL_POOL", "in_l3", "not_in_l3"):
                        comp = dw[~m] if tag != "ALL_POOL" else None
                    else:
                        comp = dw_l3[~fn(dw_l3).to_numpy(bool)]
                    met = calc_d15_metrics(sub, comp)
                    row = {"pool": pname, "window": wname, "exit_mode": "KeepZT_T2C", "tag": tag, "comp_base": "inL3_nonhit" if tag not in ("ALL_POOL", "in_l3", "not_in_l3") else "all", **met}
                    if tag not in ("ALL_POOL", "in_l3", "not_in_l3"):
                        met_all = calc_d15_metrics(sub, dw[~m])
                        row["p_welch_vs_all"] = met_all["p_welch"]
                    else:
                        row["p_welch_vs_all"] = np.nan
                    out.append(row)
                    if include_t2 and tag in ("ALL_POOL", "ai_r1", "ai_top2", "ai_top3", "ai_avoid", "R2_to_R1", "consec_top2_2d"):
                        met2 = calc_d15_metrics(sub, comp, "t2_net_080", "t2_net_120", "t2_hs300_ret")
                        out.append({"pool": pname, "window": wname, "exit_mode": "T2_Close", "tag": tag, "comp_base": "inL3_nonhit", "p_welch_vs_all": np.nan, **met2})
        return pd.DataFrame(out)

    return _eval_specs(rank_specs, include_t2=True), _eval_specs(trans_specs, include_t2=False)


def run_mother_b(s61: pd.DataFrame) -> pd.DataFrame:
    groups = [
        ("S61_ALL_MAIN", s61[~s61["strategy_id"].isin(["s_abn12", "s_duli_20cm_nosw", "s_fangong_legs"])]),
        ("S61_LADDER_10CM", s61[s61["strategy_id"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5"])]),
        ("S61_20CM_3LEGS", s61[s61["strategy_id"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"])]),
        ("S61_HIGH_ABN", s61[s61["strategy_id"].isin(["s_high", "s_abn12_ge13T"])]),
        ("S61_TRANSIENT_4", s61[s61["strategy_id"].isin(["s_5ban", "s_duli_20cm", "s_duli_kayidong", "s_duli_4b"])]),
    ]
    for sid in sorted(s61["strategy_id"].unique()):
        groups.append((sid, s61[s61["strategy_id"] == sid]))

    tags = [
        ("ALL", lambda d: pd.Series(True, index=d.index)),
        ("in_l3", lambda d: d["in_l3"].astype(bool)),
        ("ai_r1", lambda d: d["ai_r1"].astype(bool)),
        ("ai_top2", lambda d: d["ai_top2"].astype(bool)),
        ("ai_top3", lambda d: d["ai_top3"].astype(bool)),
        ("ai_l1_top3", lambda d: d["ai_l1_top3"].astype(bool)),
        ("ai_avoid", lambda d: d["ai_avoid"].astype(bool)),
        ("tab_top3", lambda d: d["tab_top3"].astype(bool)),
        ("tab_top5", lambda d: d["tab_top5"].astype(bool)),
        ("ai_top3_tech", lambda d: d["ai_top3_tech"].astype(bool)),
        ("ai_top3_nontech", lambda d: d["ai_top3_nontech"].astype(bool)),
        ("R2_to_R1", lambda d: d["R2_to_R1"].astype(bool)),
        ("consec_top2_2d", lambda d: d["consec_top2_2d"].astype(bool)),
        ("consec_r1_2d", lambda d: d["consec_r1_2d"].astype(bool)),
        ("d3_plus_top2", lambda d: d["d3_plus_top2"].astype(bool)),
        ("HIGH_RES_UNION", lambda d: (d["ai_top3"] | d["tab_top3"] | d["R2_to_R1"] | d["consec_top2_2d"]).astype(bool)),
        ("NON_HIGH_RES", lambda d: ~(d["ai_top3"] | d["tab_top3"] | d["R2_to_R1"] | d["consec_top2_2d"]).astype(bool)),
    ]

    out = []
    for gname, dg in groups:
        for wname, lo, hi in WINDOWS:
            dw = dg[(dg["buy_date"] >= lo) & (dg["buy_date"] <= hi)]
            if dw.empty:
                continue
            for tname, fn in tags:
                m = fn(dw).to_numpy(bool)
                sub = dw[m]
                comp = dw[~m] if tname != "ALL" else None
                met = calc_d15_metrics(sub, comp)
                out.append({"strategy_group": gname, "window": wname, "tag": tname, **met})
    return pd.DataFrame(out)


def _open_gate_ok(df: pd.DataFrame) -> pd.Series:
    ok = pd.Series(True, index=df.index)
    op = df["open_ret_t1"]
    ok = np.where(df["pool"] == "bare_1to2", (op >= 0.022) & (op <= 0.078), ok)
    ok = np.where(df["pool"] == "bare_2to3", (op >= -0.065) & (op <= 0.025), ok)
    ok = np.where(df["pool"] == "bare_3to4", (op >= 0.030) & (op <= 0.092), ok)
    ok = np.where(df["pool"] == "bare_4to5", (op >= 0.020) & (op <= 0.075), ok)
    ok = np.where(df["pool"] == "bare_20cm_1b", op <= -0.020, ok)
    return pd.Series(ok, index=df.index, dtype=bool)


def run_mother_c_and_gates(bare: pd.DataFrame, untrig: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rej = bare[~bare["in_s61_triggered"].astype(bool)].copy()
    rej["open_gate_ok"] = _open_gate_ok(rej)
    rej["reg_or_zdjk"] = rej["zdjk_active"].astype(bool) | (rej["reg_letter_10d"] > 0) | (rej["reg_risk_10d"] > 0) | (rej["halt_10d"] > 0)
    rej["high_res_ai"] = rej["ai_top3"].astype(bool) | rej["R2_to_R1"].astype(bool) | rej["consec_top2_2d"].astype(bool)
    rej["high_res_strict"] = rej["ai_r1"].astype(bool) | rej["R2_to_R1"].astype(bool) | rej["consec_top2_2d"].astype(bool)

    rows_c: list[dict[str, Any]] = []
    # C1: Rejected bare pool resonance vs non-resonance
    for pname in ["bare_ALL", "bare_1to2", "bare_2to3", "bare_3to4", "bare_4to5", "bare_20cm_1b"]:
        dp = rej if pname == "bare_ALL" else rej[rej["pool"] == pname]
        for wname, lo, hi in WINDOWS:
            dw = dp[(dp["buy_date"] >= lo) & (dp["buy_date"] <= hi)]
            for tname, m in [
                ("REJ_ALL", pd.Series(True, index=dw.index)),
                ("REJ_ai_r1", dw["ai_r1"].astype(bool)),
                ("REJ_ai_top2", dw["ai_top2"].astype(bool)),
                ("REJ_ai_top3", dw["ai_top3"].astype(bool)),
                ("REJ_R2_to_R1", dw["R2_to_R1"].astype(bool)),
                ("REJ_consec_top2_2d", dw["consec_top2_2d"].astype(bool)),
                ("REJ_consec_r1_2d", dw["consec_r1_2d"].astype(bool)),
                ("REJ_tab_top5", dw["tab_top5"].astype(bool)),
                ("REJ_high_res_ai", dw["high_res_ai"]),
                ("REJ_non_res_inL3", dw["in_l3"].astype(bool) & (~dw["high_res_ai"])),
            ]:
                sub = dw[m]
                comp = dw[dw["in_l3"].astype(bool) & (~m)] if tname not in ("REJ_ALL", "REJ_non_res_inL3") else None
                met = calc_d15_metrics(sub, comp)
                rows_c.append({"section": "C1_bare_rejected", "pool": pname, "window": wname, "tag": tname, **met})

    # C1b: Explicit S6.1 near-miss untriggered candidates
    if not untrig.empty:
        for tname, m in [
            ("UNTRIG_ALL", pd.Series(True, index=untrig.index)),
            ("UNTRIG_ai_top3", untrig["ai_top3"].astype(bool)),
            ("UNTRIG_tab_top5", untrig["tab_top5"].astype(bool)),
            ("UNTRIG_non_top3", ~untrig["ai_top3"].astype(bool)),
        ]:
            met = calc_d15_metrics(untrig[m], untrig[~m] if tname != "UNTRIG_ALL" else None)
            rows_c.append({"section": "C1b_s61_untrig", "pool": "s61_untrig", "window": "2Y_2025_2026", "tag": tname, **met})

    # C2: Hard-gate drag audit on High-Resonance (ai_top3) rejected pool
    gate_defs = [
        ("gate_zdjk_or_reg", lambda d: d["reg_or_zdjk"]),
        ("gate_tox_90d", lambda d: d["tox_90d"].astype(bool)),
        ("gate_yizi_T", lambda d: d["is_yizi_T"].astype(bool)),
        ("gate_open_out_of_win", lambda d: ~d["open_gate_ok"]),
        ("gate_open_high_gt2.5_2to3", lambda d: d["open_ret_t1"] > 0.025),
        ("gate_open_high_gt7.8_1to2", lambda d: d["open_ret_t1"] > 0.078),
        ("gate_mkt_lt_13T", lambda d: d["mkt_amt_T"] < 1.3),
        ("gate_float_mv_out_18_220", lambda d: (d["float_mv_yi_T"] < 18.0) | (d["float_mv_yi_T"] > 220.0)),
        ("gate_close_gt_60", lambda d: d["close_T"] > 60.0),
    ]
    for pname in ["bare_ALL", "bare_1to2", "bare_2to3", "bare_3to4", "bare_20cm_1b"]:
        dp = rej if pname == "bare_ALL" else rej[rej["pool"] == pname]
        for res_lbl, res_col in [("ai_top3", "ai_top3"), ("strict_r1_trans", "high_res_strict")]:
            dr = dp[dp[res_col].astype(bool)]
            for gname, gfn in gate_defs:
                if ("2to3" in gname and pname != "bare_2to3") or ("1to2" in gname and pname != "bare_1to2"):
                    continue
                blk = gfn(dr).to_numpy(bool)
                met_b = calc_d15_metrics(dr[blk], dr[~blk])
                met_p = calc_d15_metrics(dr[~blk], None)
                rows_c.append({"section": f"C2_gate_drag_{res_lbl}", "pool": pname, "window": "2Y_2025_2026", "tag": f"{gname}__BLOCKED", **met_b})
                rows_c.append({"section": f"C2_gate_drag_{res_lbl}", "pool": pname, "window": "2Y_2025_2026", "tag": f"{gname}__PASSED", **met_p})

    # C3: Concrete case studies (high-resonance rejected top winners, losers, and 2to3 tox_90d/open_ret examples)
    hi_rej = rej[rej["high_res_strict"]].copy()
    hi_rej_2to3 = hi_rej[hi_rej["pool"] == "bare_2to3"].sort_values("net_ret_080", ascending=False)
    hi_rej_1to2 = hi_rej[hi_rej["pool"] == "bare_1to2"].sort_values("net_ret_080", ascending=False)
    cases = pd.concat([
        hi_rej_2to3.head(8), hi_rej_2to3.tail(5),
        hi_rej_1to2.head(6), hi_rej_1to2.tail(4),
    ], ignore_index=True)
    case_cols = [
        "pool", "sig_date", "buy_date", "exit_date", "code6", "name", "open_ret_t1", "sealed_zt_t1",
        "net_ret_080", "hs300_ret", "ai_rank", "R2_to_R1", "consec_r1_2d", "consec_top2_2d",
        "matched_l3_ids", "matched_l1s", "tox_90d", "zdjk_active", "reg_letter_10d", "is_yizi_T", "mkt_amt_T",
    ]
    return pd.DataFrame(rows_c), cases[case_cols]


def main() -> None:
    t0 = time.time()
    bare = pd.read_parquet(CACHE_DIR / "mother_a_bare_2y.parquet")
    s61 = pd.read_parquet(CACHE_DIR / "mother_b_s61_2y.parquet")
    untrig = pd.read_parquet(CACHE_DIR / "mother_c_untrig_2y.parquet")

    df_a_rank, df_a_trans = run_mother_a(bare)
    df_b = run_mother_b(s61)
    df_c, df_cases = run_mother_c_and_gates(bare, untrig)

    df_a_rank.to_csv(CUR / "w6_mother_a_bare_resonance.csv", index=False)
    df_a_trans.to_csv(CUR / "w6_mother_a_transitions_tech_split.csv", index=False)
    df_b.to_csv(CUR / "w6_mother_b_s61_resonance.csv", index=False)
    df_c.to_csv(CUR / "w6_mother_c_rejected_and_gate_drag.csv", index=False)
    df_cases.to_csv(CUR / "w6_case_studies_rejected.csv", index=False)
    print(f"[W6 Step2 DONE] {time.time()-t0:.1f}s | A_rank={len(df_a_rank)} | A_trans={len(df_a_trans)} | B={len(df_b)} | C={len(df_c)} | cases={len(df_cases)}", flush=True)


if __name__ == "__main__":
    main()
