#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_v2_merged_showdown.py — 4-Way 100% Single-Slot Merged Final Showdown (Wave 1B-V2).
Swaps in only Go-passing V2 legs (政策/轮动/主升浪) while keeping No-Go 美股映射 at intact V3.3,
and runs full ablations, 2026-11-27 Dec-2 parity check, 2024-12-31 truncation parity,
and builds top-level gate artifacts (report.md, summary.json, trades_best.csv, factor_atlas_200plus.csv).
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

V2_DIR = Path(__file__).resolve().parent
ROOT_V34 = V2_DIR.parent
for p in (str(ROOT_V34), str(V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import v3_coev_factor_bridge as br  # noqa: E402
import v2_intact_bridge as v2  # noqa: E402
import step1_is_anatomy_runner as s1r  # noqa: E402
import v2_report_utils as ru  # noqa: E402
from track_s1.run_s1_v2_10rounds import compute_s1_v2_scorecard  # noqa: E402
from track_s2.run_s2_v2_10rounds import compute_s2_v2_scorecard  # noqa: E402
from track_s3.run_s3_v2_10rounds import compute_s3_v2_scorecard  # noqa: E402
from track_s4.run_s4_v2_10rounds import compute_s4_v2_scorecard  # noqa: E402

assert "yfinance" not in sys.modules

KEEP_COLS = [
    "date", "ti", "j", "j_sub", "ticker", "code", "sw2", "macro_gate",
    "score_v33_orig", "score_v33_qcore", "score_theme_secin20", "s4_strict_gate",
    "s1_tie_orig", "s2_tie_orig", "s3_tie_orig", "fwd_buyable", "fwd_ret",
]


def _load_slim_scored(end_cutoff: str = "2026-12-02") -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    slim: dict[str, pd.DataFrame] = {}
    sh: dict[str, Any] = {}

    # S1
    df, sh = v2.load_v2_track("S1", end_cutoff=end_cutoff)
    df, _ = s1r.add_v2_2nd_order_factors(df)
    sc = compute_s1_v2_scorecard(df, dict(w_e2=0.45, w_e3=0.4, w_s34=0.5, w_anti=1.0))
    cols = [c for c in KEEP_COLS + ["sc_s1_v2", "s1_tie_v2"] if c in sc.columns]
    slim["S1"] = sc[cols].copy()
    del df, sc; gc.collect()

    # S2
    df, _ = v2.load_v2_track("S2", end_cutoff=end_cutoff)
    df, _ = s1r.add_v2_2nd_order_factors(df)
    sc = compute_s2_v2_scorecard(df, dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=1.0, w_anti=1.0))
    cols = [c for c in KEEP_COLS + ["sc_s2_v2", "s2_tie_v2"] if c in sc.columns]
    slim["S2"] = sc[cols].copy()
    del df, sc; gc.collect()

    # S3 (both Orig V2 and Theme V2)
    df, _ = v2.load_v2_track("S3", end_cutoff=end_cutoff)
    df, _ = s1r.add_v2_2nd_order_factors(df)
    sc_o = compute_s3_v2_scorecard(df, dict(base_col="score_v33_orig", w_pos=1.0, w_anti=1.0))
    sc_t = compute_s3_v2_scorecard(df, dict(base_col="score_theme_secin20", w_pos=1.0, w_anti=1.0))
    sc_o["sc_s3_th_v2"] = sc_t["sc_s3_v2"]
    cols = [c for c in KEEP_COLS + ["sc_s3_v2", "sc_s3_th_v2", "s3_tie_v2"] if c in sc_o.columns]
    slim["S3"] = sc_o[cols].copy()
    del df, sc_o, sc_t; gc.collect()

    # S4
    df, _ = v2.load_v2_track("S4", end_cutoff=end_cutoff)
    df, _ = s1r.add_v2_2nd_order_factors(df)
    sc = compute_s4_v2_scorecard(df, dict(w_pos=1.0, w_anti=1.0))
    cols = [c for c in KEEP_COLS + ["sc_s4_v2", "s4_tie_v2"] if c in sc.columns]
    slim["S4"] = sc[cols].copy()
    del df, sc; gc.collect()
    return slim, sh


def _eval_merged_suite(cfgs: dict[str, Any], sh: dict[str, Any], end_date: str | None = None) -> dict[str, Any]:
    ed = end_date or str(sh["dates"][-1])
    res: dict[str, Any] = {}
    res["IS"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.IS_START, v2.IS_END, v2.IS_END, False, False)[1]
    res["VAL_RAW"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.VAL_START, v2.VAL_END, v2.VAL_END, False, False)[1]
    res["VAL_EX924"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.VAL_START, v2.VAL_END, v2.VAL_END, True, False)[1]
    res["VAULT"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.VAULT_START, ed, ed, False, False)[1]
    t_full, s_full = v2.simulate_v2_merged(cfgs, sh, 30.0, "B", v2.IS_START, ed, ed, False, False)
    res["FULL_30BPS"] = s_full
    res["FULL_50BPS"] = v2.simulate_v2_merged(cfgs, sh, 50.0, "B", v2.IS_START, ed, ed, False, False)[1]
    res["FULL_120BPS"] = v2.simulate_v2_merged(cfgs, sh, 120.0, "B", v2.IS_START, ed, ed, False, False)[1]
    res["FULL_MODE_A"] = v2.simulate_v2_merged(cfgs, sh, 30.0, "A", v2.IS_START, ed, ed, False, False)[1]
    res["trades_full"] = t_full
    return res


def _build_cfgs(slim: dict[str, pd.DataFrame], variant: str) -> dict[str, Any]:
    s4_strict = (slim["S4"]["s4_strict_gate"] == 1).to_numpy(bool)
    base = {
        "S1": {"df": slim["S1"], "score_col": "score_v33_orig", "thr": 125.0, "H": 40, "tie_col": "s1_tie_orig"},
        "S2": {"df": slim["S2"], "score_col": "score_v33_qcore", "thr": 91.0, "H": 10, "tie_col": "s2_tie_orig"},
        "S3": {"df": slim["S3"], "score_col": "score_v33_orig", "thr": 118.0, "H": 10, "tie_col": "s3_tie_orig"},
        "S4": {"df": slim["S4"], "score_col": "score_v33_orig", "thr": 118.0, "H": 20, "tie_col": "j", "extra_filter": s4_strict},
    }
    v2_s1 = {"df": slim["S1"], "score_col": "sc_s1_v2", "thr": 68.0, "H": 40, "tie_col": "s1_tie_v2"}
    v2_s2 = {"df": slim["S2"], "score_col": "sc_s2_v2", "thr": 68.0, "H": 10, "tie_col": "s2_tie_v2"}
    v2_s3 = {"df": slim["S3"], "score_col": "sc_s3_v2", "thr": 68.0, "H": 10, "tie_col": "s3_tie_v2"}
    v2_s3th = {"df": slim["S3"], "score_col": "sc_s3_th_v2", "thr": 68.0, "H": 10, "tie_col": "s3_tie_v2"}
    v2_s4 = {"df": slim["S4"], "score_col": "sc_s4_v2", "thr": 69.5, "H": 20, "tie_col": "s4_tie_v2"}

    if variant == "Intact_Qcore_SW2":
        return base
    if variant == "GoOnly_S1S2S3V2_S4Intact":
        return {"S1": v2_s1, "S2": v2_s2, "S3": v2_s3, "S4": base["S4"]}
    if variant == "S2S3V2_S1S4Intact":
        return {"S1": base["S1"], "S2": v2_s2, "S3": v2_s3, "S4": base["S4"]}
    if variant == "GoPlus_S3ThemeV2":
        return {"S1": v2_s1, "S2": v2_s2, "S3": v2_s3th, "S4": base["S4"]}
    if variant == "All4_V2":
        return {"S1": v2_s1, "S2": v2_s2, "S3": v2_s3, "S4": v2_s4}
    raise ValueError(variant)


def _merge_factor_atlas() -> pd.DataFrame:
    dfs = []
    for s in ("s1", "s2", "s3", "s4"):
        d = pd.read_csv(V2_DIR / f"track_{s}" / "factor_atlas_200plus.csv")
        d = d[["factor", "dim", "source_strategy", "desc", "ic_is", "yr_consistent", "is_anti_poison", "decollinear_kept"]].rename(
            columns={"ic_is": f"ic_is_{s}", "yr_consistent": f"yr_cons_{s}"}
        )
        dfs.append(d)
    m = dfs[0]
    for d in dfs[1:]:
        m = pd.merge(m, d[["factor", f"{d.columns[4]}", f"{d.columns[5]}"]], on="factor", how="outer")
    m["mean_abs_ic_is"] = m[["ic_is_s1", "ic_is_s2", "ic_is_s3", "ic_is_s4"]].abs().mean(axis=1).round(4)
    m = m.sort_values("mean_abs_ic_is", ascending=False).reset_index(drop=True)
    m.to_csv(V2_DIR / "factor_atlas_200plus.csv", index=False)
    return m


def main() -> None:
    slim, sh = _load_slim_scored("2026-12-02")
    variants = ["Intact_Qcore_SW2", "GoOnly_S1S2S3V2_S4Intact", "S2S3V2_S1S4Intact", "GoPlus_S3ThemeV2", "All4_V2"]
    results: dict[str, Any] = {}
    results_1127: dict[str, Any] = {}

    for vname in variants:
        cfgs = _build_cfgs(slim, vname)
        ev = _eval_merged_suite(cfgs, sh, "2026-12-02")
        ev1127 = _eval_merged_suite(cfgs, sh, "2026-11-27")
        if vname == "GoOnly_S1S2S3V2_S4Intact":
            t_best = ev["trades_full"].copy()
            t_best.to_csv(V2_DIR / "trades_best.csv", index=False)
            # Per-strategy breakdown in GoOnly
            bd = {}
            for fam, grp in t_best.groupby("strat"):
                rets = grp["ret"].to_numpy(float)
                bd[str(fam)] = {"n": int(len(grp)), "wr_pct": round(float(np.mean(rets > 0) * 100.0), 1),
                                "mean_pct": round(float(np.mean(rets) * 100.0), 2), "prod": round(float(np.prod(1.0 + rets)), 3)}
            results["GoOnly_strat_breakdown"] = bd
        ev.pop("trades_full", None)
        ev1127.pop("trades_full", None)
        results[vname] = ev
        results_1127[vname] = ev1127

    # Truncation 2024-12-31 parity on GoOnly merged (release full-window arrays first for RSS < 1800 MB)
    t_fl, _ = v2.simulate_v2_merged(_build_cfgs(slim, "GoOnly_S1S2S3V2_S4Intact"), sh, 30.0, "B", v2.IS_START, "2024-12-16", "2024-12-31", False, False)
    del slim, sh
    gc.collect()
    slim_tr, sh_tr = _load_slim_scored("2024-12-31")
    t_tr, _ = v2.simulate_v2_merged(_build_cfgs(slim_tr, "GoOnly_S1S2S3V2_S4Intact"), sh_tr, 30.0, "B", v2.IS_START, "2024-12-16", "2024-12-31", False, False)
    del slim_tr, sh_tr
    gc.collect()
    ret_diff = float(np.max(np.abs(t_tr["ret"].to_numpy() - t_fl["ret"].to_numpy()))) if (len(t_tr) == len(t_fl) and not t_tr.empty) else 999.0
    trunc = {"cutoff": "2024-12-31", "n_trades_tr": int(len(t_tr)), "n_trades_fl": int(len(t_fl)), "max_trade_ret_diff": round(ret_diff, 8), "passed": bool(len(t_tr) == len(t_fl) and ret_diff < 1e-6)}

    fa = _merge_factor_atlas()

    # Load individual track summaries for consolidated JSON/Report
    tracks_verdicts = {}
    mono_merged = {}
    for s in ("s1", "s2", "s3", "s4"):
        sj = json.loads((V2_DIR / f"track_{s}" / "summary.json").read_text(encoding="utf-8"))
        tracks_verdicts[s] = {"strategy_cn": sj["strategy_cn"], "verdict": sj["verdict"], "verdict_reason": sj["verdict_reason"]}
        mono_merged[s] = sj["monotonicity"]

    base_ref = ru.load_v2_baselines()
    go_ev = results["GoOnly_S1S2S3V2_S4Intact"]
    go_1127 = results_1127["GoOnly_S1S2S3V2_S4Intact"]
    int_ev = results["Intact_Qcore_SW2"]

    summary = {
        "title": "A股长线六策略协同演化 Wave 1B-V2（健全底盘强强联合版）总决战",
        "peak_rss_mb": br.rss_mb(),
        "n_unique_factors": int(fa["factor"].nunique()),
        "track_verdicts": tracks_verdicts,
        "scorecard": {
            "GoOnly_Rule": "政策V2(68.0) + 轮动V2(68.0) + 主升浪V2(68.0) + 美股映射_健全V3.3原版(118, s4_strict_gate==1)",
            "NoGo_Kept_Intact": ["美股映射(S4_V2 VAULT=0.992x/FULL=7.586x < 原版8.424x, 诚实判No Go保留原版)"],
        },
        "merged_20261202": results,
        "merged_20261127_vs_3455x": results_1127,
        "dec2_reference_baselines": base_ref["v2_rebuilt_20261202"]["Merged_Ref_20261127"],
        "monotonicity": mono_merged,
        "truncation_20241231": trunc,
        "d15_checks": {"ex3_full": go_ev["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": go_ev["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (V2_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# 六策略因子互哺协同演化（Wave 1B-V2 · 健全底盘强强联合版）总决战报告",
        "",
        "## 一、四策略独立裁决（先独立，后合并）",
        "| 策略 | 裁决 | 核心对照结论 |",
        "|---|---|---|",
    ]
    for s in ("s1", "s2", "s3", "s4"):
        tv = tracks_verdicts[s]
        md.append(f"| {tv['strategy_cn']} | **{tv['verdict']}** | {tv['verdict_reason']} |")

    md += [
        "",
        "## 二、四路单仓 100% 合并总决战（2021-01-04 至 2026-12-02 · Mode B 30bps）",
        ru.D15_HDR,
    ]
    for vn in variants:
        md.append(ru.fmt_d15_row(vn, results[vn]))

    md += [
        "",
        "## 三、对齐 2026-11-27 现役 `34.55x / 34.61x` 截断横比",
        ru.D15_HDR,
    ]
    for vn in ("Intact_Qcore_SW2", "GoOnly_S1S2S3V2_S4Intact", "S2S3V2_S1S4Intact", "GoPlus_S3ThemeV2"):
        md.append(ru.fmt_d15_row(f"{vn}(至11-27)", results_1127[vn]))
    md += [
        "",
        f"- 截断零漂移（2024-12-31）：`passed={trunc['passed']}` (`n={trunc['n_trades_tr']}/{trunc['n_trades_fl']}`, `diff={trunc['max_trade_ret_diff']}`)",
        f"- `GoOnly` 各腿贡献拆分：`{results['GoOnly_strat_breakdown']}`",
    ]
    (V2_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n=== 4-WAY MERGED SHOWDOWN (2021-01-04..2026-12-02) ===")
    print(ru.D15_HDR)
    for vn in variants:
        print(ru.fmt_d15_row(vn, results[vn]))
    print("\n=== ALIGNED TO 2026-11-27 (vs 现役 34.55x / 34.61x) ===")
    print(ru.D15_HDR)
    for vn in ("Intact_Qcore_SW2", "GoOnly_S1S2S3V2_S4Intact", "S2S3V2_S1S4Intact", "GoPlus_S3ThemeV2"):
        print(ru.fmt_d15_row(vn, results_1127[vn]))
    print("GoOnly Breakdown:", results["GoOnly_strat_breakdown"])
    print("Trunc 2024-12-31:", trunc, "Factors:", fa["factor"].nunique(), "RSS:", br.rss_mb())


if __name__ == "__main__":
    main()
