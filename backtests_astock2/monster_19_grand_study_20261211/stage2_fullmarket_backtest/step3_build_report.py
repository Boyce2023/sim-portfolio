#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_build_report.py — Build STAGE2_MONSTER_BACKTEST_REPORT.md and stage2_summary.json programmatically."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")


def _fmt_d15_table(rows: list[dict[str, Any]], true_ex: list[dict[str, Any]]) -> list[str]:
    tex_lk = {(x["bps"], x["Window"], x["Port"]): x["true_ex3_mult"] for x in true_ex}
    lines = ["| bps | Window | Port | Mult | CAGR% | MDD% | Calmar | WR% | Payoff | Ex3(Port) | CSI300% | Excess% | N |", "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    wins = ["IS_21_23", "VAL_24_25_EX924", "VAL_24_25_FULL", "OOS_26_1202", "OOS_26_FULL", "FULL_21_26_EX924", "FULL_21_26_ALL"]
    lk = {(r["bps"], r["Window"], r["Port"]): r for r in rows}
    for bps in (30, 80, 120):
        ports = ("EW_Top1",) if bps == 30 else ("EW_Pool", "EW_Top1", "2Slot", "Act_1S")
        for w in wins:
            for p in ports:
                r = lk.get((bps, w, p))
                if not r:
                    continue
                ex3 = tex_lk.get((bps, w, p))
                ex3_s = f"{ex3:.2f}x" if ex3 is not None else "n/a"
                lines.append(f"| {bps} | {w} | {p} | {r['mult']:.3f}x | {r['cagr_pct']:+.1f}% | {r['mdd_pct']:.1f}% | {r['calmar']:.2f} | {r['wr_pct']:.1f}% | {r['pnl_ratio']:.2f} | {ex3_s} | {r['c300_pct']:+.1f}% | {r['ex300_pct']:+.1f}% | {r['n']} |")
    return lines


def _fmt_paired_table(paired: list[dict[str, Any]]) -> list[str]:
    lines = ["| Exit | Win | N | Mean_r% | Delta_Mean_pp | Delta_ExTop1_pp | Chg_WR% |", "|---|---|---:|---:|---:|---:|---:|"]
    for p in paired:
        if p["bps"] == 80:
            lines.append(f"| {p['Exit']} | {p['Win']} | {p['N']} | {p['Mean_r%']:+.3f}% | {p['Delta_Mean_pp']:+.3f} | {p['Delta_ExTop1_pp']:+.3f} | {p['Chg_WR%']:.1f}% |")
    return lines


def main() -> None:
    core = json.loads((OUT_DIR / "stage2_core_results.json").read_text())
    rt = json.loads((OUT_DIR / "stage2_redteam.json").read_text())
    verdicts = {
        "TrackA": "FAIL",
        "TrackB": "FAIL",
        "TrackC": "FAIL",
        "recommendation": "DO NOT deploy Track A, Track B, or Track C standalone or as L5.1 empty-day fill. Keep L5.1 (409.55x @80bps, OOS26 4.586x) untouched.",
    }
    summary = {
        "verdicts": verdicts,
        "l51_baseline": core["l51_baseline"],
        "tracks_overview": {},
        "redteam": rt,
        "live_2026_top15_gainers": core["live_2026_top15_gainers"],
    }
    md: list[str] = [
        "# RD058 Stage 2 Full-Market Backtest & Blind 2026 OOS Audit Report",
        "",
        "## 1. Executive Verdict",
        "",
        "- **Bottom Line**: **ALL THREE small-cap monster-capture tracks (`Track A`, `Track B`, `Track C`) FAIL Blind `2026 OOS` (`0.675x–0.847x` at `80/120bps`)** and **dilute `L5.1` when used as empty-day fill (`L5.1 2026 OOS 4.586x -> 3.198x–4.232x` @80bps)**. Meanwhile `L5.1` (`255d`, `409.55x` @80bps, `322.15x` @120bps) earned **`4.586x` (`4.846x` @30bps, `4.389x` @120bps) in `2026 OOS`**. **Recommendation: KEEP `L5.1` UNTOUCHED; REJECT all three small-cap sleeves.**",
        "- **Track A (`M_WAVE1_RIDE_EARLY`, frozen `thr=114.0`, `THICK_20_10_H30`) — `FAIL`**: Failed `VAL` (`0.837x`/`0.819x`) AND `2026 OOS` (`0.847x`/`0.833x`), failed `50x` perturbation (`med=0.892x`, `44% > 1x`, `OOS26 4% > 1x`), caught `1/13` post-2021 roster (`正丹股份 +12.37%` Pool only) and `0/15` 2026 live top gainers.",
        "- **Track B (`M_WAVE2_REIGNITE_SHRINK_DIP`, frozen `thr=125.0`, `WAVE_MA10_H25`) — `FAIL`**: Cleared `IS` (`1.319x`/`1.186x`) & `VAL` (`1.148x`/`1.068x`) & `FULL 50x` (`med=1.497x`, `100% > CSI300`), then **collapsed in Blind `2026 OOS` (`0.742x`/`0.719x`, `OOS26 50x 16% > 1x`)**, caught `1/13` roster (`天普股份 +228.71%` Pool only) and `0/15` 2026 live top gainers.",
        "- **Track C (`M_TREND_ALL_1ST`, frozen `thr=107.0`, `THICK_20_10_H30`) — `FAIL`**: Note `20cm`-only (`C_20CM_1ST`) failed even `IS+VAL` (`0.96x`/`0.96x`). Broad `10cm+20cm` 1st-day breakouts (`prev_avm20 < 1.5`) cleared `IS` (`1.534x`/`1.387x`) & `VAL` (`1.317x`/`1.232x`) & `FULL 50x` (`med=1.295x`, `98% > CSI300`), caught `1/13` roster (`中通客车 -16.05%`) & `1/15` 2026 top gainers (`九州一轨 +30.03%`), **then collapsed in Blind `2026 OOS` (`0.695x`/`0.675x`, `OOS26 50x 8% > 1x`)**.",
        "",
        "## 2. Red-Team Integrity Gates (ALL PASS)",
        "",
        "- **Temporal Lock**: Parameters calibrated and frozen in `frozen_monster_specs.json` strictly on `IS (2021-01-04..2023-12-31) + VAL (2024-01-01..2025-12-31)` before single Blind `2026 OOS` execution.",
        "- **Physical Truncation (`2024-12-31` raw rebuild)**: `max_score_diff == 0.0`, `n_mask_diff == 0`, `top1_exact_equal == True` for ALL 3 tracks (`149/149`, `596/596`, `393/393` Top-1 picks identical).",
        "- **5-Trade Raw `a_daily.parquet` Spot-Check**: `5/5 PASS` (`abs_diff = 8.5e-9 .. 1.8e-7 < 1e-6`).",
        "",
    ]
    for tk in ("TrackA", "TrackB", "TrackC"):
        t = core["tracks"][tk]
        cfg = t["spec"]
        it = t["integration"]
        p50 = rt["perturbation_50x"][tk]
        tr_win = {(r["bps"], r["Window"], r["Port"]): r for r in t["d15"]}
        summary["tracks_overview"][tk] = {
            "verdict": verdicts[tk], "name": cfg["name"], "exit_mode": cfg["exit_mode"], "thr": cfg["thr"], "nD_full": t["nD_full"],
            "ew_top1_80": {w: tr_win[(80, w, "EW_Top1")]["mult"] for w in ("IS_21_23", "VAL_24_25_EX924", "OOS_26_1202", "OOS_26_FULL", "FULL_21_26_EX924")},
            "ew_top1_120": {w: tr_win[(120, w, "EW_Top1")]["mult"] for w in ("IS_21_23", "VAL_24_25_EX924", "OOS_26_1202", "OOS_26_FULL", "FULL_21_26_EX924")},
            "recall_counts": {k: t["roster_recall"][k] for k in ("pool_n", "top1_n", "2slot_n", "1slot_n")},
            "corr_l51_s44": {k: it[k] for k in ("corr_l51_all_80bps", "corr_l51_act_80bps", "corr_s44_all_80bps", "corr_s44_act_80bps", "overlap_top1_vs_l51_top1", "overlap_pool_vs_l51_pool", "overlap_top1_vs_s44")},
            "fill_80bps": [x for x in it["fill_rows"] if x["bps"] == 80 and x["Window"] in ("OOS26_1202", "FULL_1202")],
            "perturbation_50x": p50,
            "ledger_csv": t["ledger_csv"],
        }
        md.extend([f"## {tk}: {cfg['name']} (thr={cfg['thr']}, exit={cfg['exit_mode']}, Verdict: {verdicts[tk]})", "", "### Full D15 Metrics (30 / 80 / 120 bps)", ""])
        md.extend(_fmt_d15_table(t["d15"], t["true_ex_topn"]))
        md.extend(["", "### Fixed-Buy Paired Exit Mirror (80 bps, Top-1)", ""])
        md.extend(_fmt_paired_table(t["paired_exits"]))
        rc = t["roster_recall"]
        md.extend(["", f"### 13-Monster Recall (`Pool={rc['pool_n']}/13`, `Top1={rc['top1_n']}/13`, `2S={rc['2slot_n']}/13`, `1S={rc['1slot_n']}/13`)", ""])
        for h in rc["pool_hits"]:
            md.append(f"- Pool Catch: `{h['code6']} {h['name']}` | first={h['first_entry']} ({h['first_ret_pct']:+.2f}%) | best={h['best_entry']}..{h['best_exit']} ({h['best_ret_pct']:+.2f}%, {h['reason']})")
        if not rc["pool_hits"]:
            md.append("- None")
        md.extend(["", "### Top 10 Blind 2026 OOS Catches (EW_Top1 @80bps, fallback Pool if fewer)", ""])
        md.append("| Entry | Exit | Code6 | Name | Ret_80bps% | Days | Reason |")
        md.append("|---|---|---|---|---:|---:|---|")
        for c in t["top10_oos26"]["top1_top10"]:
            md.append(f"| {c['entry_date']} | {c['exit_date']} | {c['code6']} | {c['name']} | {c['ret_80bps_pct']:+.2f}% | {c['days']} | {c['reason']} |")
        md.extend([
            "", f"### Orthogonality vs L5.1 & S4.4 + 50x Perturbation",
            f"- Daily Return Corr (80bps `..2026-12-02`): vs `L5.1` all/act = `{it['corr_l51_all_80bps']:+.4f}` / `{it['corr_l51_act_80bps']:+.4f}` (`Top1 overlap={it['overlap_top1_vs_l51_top1']}`, `Pool overlap={it['overlap_pool_vs_l51_pool']}`); vs `S4.4` all/act = `{it['corr_s44_all_80bps']:+.4f}` / `{it['corr_s44_act_80bps']:+.4f}` (`Top1 overlap={it['overlap_top1_vs_s44']}`).",
            f"- `50x ±10%` Joint Perturb: FULL med=`{p50['med_full_80']:.4f}x` (ret `{p50['ret_pct_full']}%`, `{p50['pct_beat_c300_full']}%` > CSI300, `{p50['pct_gt1_full']}%` > 1x); OOS26 med=`{p50['med_oos26_80']:.4f}x` (`{p50['pct_beat_c300_oos26']}%` > CSI300, `{p50['pct_gt1_oos26']}%` > 1x).",
            "", "| bps | Window | L51_Base | Fill+Yield | Fill+Yield_MDD | Fill_NoYield | n_disp | n_yields | n_fills |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for fr in it["fill_rows"]:
            if fr["bps"] in (80, 120) and fr["Window"] in ("IS", "VAL", "OOS26_1202", "FULL_1202"):
                md.append(f"| {fr['bps']} | {fr['Window']} | {fr['L51_Base']:.2f}x | {fr['Fill_Yield']:.2f}x | {fr['Fill_Yield_MDD']:.1f}% | {fr['Fill_NoYield']:.2f}x | {fr['n_disp']} | {fr['n_yields']} | {fr['n_fills']} |")
        md.append("")

    md.extend(["## 3. Structural Root Cause: Why Small-Cap Monster DNA Failed in 2026 OOS", "",
               "1. **2026 Live Top 15 Gainers Shifted Up in Float & Fund Ownership**: 5 of the 15 top 2026 movers (`中船特气 35.3亿/fc=0.83`, `宏和科技 44.4亿/fc=0.91`, `国际复材 52.5亿/fc=0.83`, `宏景科技 42.1亿/fc=0.87`, `铜冠铜箔 63.5亿/fc=0.80`) had institutional sponsorship (`fc_rk >= 0.80`) and/or `rfm > 35亿`, sitting inside `L5.1`'s territory rather than zero-fund microcaps.",
               "2. **Regulatory Lockout (`zdjk_active` / `reg_risk_10d`)**: Live monsters spend most of their active run flagged `safe == 0` (e.g., `宏和科技 9/226 safe`, `九州一轨 66/226`, `杭电股份 77/226`, `唯特偶 82/226`), blocking compliant entries while leaving the 95% non-monster microcaps in the tradeable pool.",
               "3. **2026 Q2-Q4 Small-Cap Reversal**: Track B was profitable in `2026Q1` (`WR=50%, avg=+4.6%`), then collapsed in `2026Q2-Q4` (`WR=0%..36%, avg=-7.6%..-8.2%`) as low-turnover small-cap shrink dips bled out instead of launching Wave 2.", "",
               "| Code6 | Name | MaxRun% | PeakDate | Jan26_RFM_Yi | CaughtBy |", "|---|---|---:|---|---:|---|"])
    for g in core["live_2026_top15_gainers"]:
        md.append(f"| {g['code6']} | {g['name']} | +{g['max_run_pct']:.1f}% | {g['peak_date']} | {g['rfm_jan26']:.1f} | {', '.join(g['caught_by']) if g['caught_by'] else 'None'} |")

    (OUT_DIR / "stage2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "STAGE2_MONSTER_BACKTEST_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Generated STAGE2_MONSTER_BACKTEST_REPORT.md and stage2_summary.json")


if __name__ == "__main__":
    main()
