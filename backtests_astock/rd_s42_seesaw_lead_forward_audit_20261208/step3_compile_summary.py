#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_compile_summary.py — Compile final 7-strategy verdict CSV & markdown report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    j20 = json.loads((OUT_DIR / "20cm_audit_results.json").read_text(encoding="utf-8"))
    j10 = json.loads((OUT_DIR / "10cm_audit_results.json").read_text(encoding="utf-8"))

    verdicts = {
        "s_20cm_l2_inst": ("PASS", "DEV与OOS双期30/80bps同涨，ex3与MDD同步改善；±2邻域7/7与50x扰动50/50全胜"),
        "s_20cm_l4_v11": ("REJECT", "DEV新增9笔均益仅+0.73%(80bps)拉低均收，OOS误杀2笔全胜(+6.36%)，±2邻域(2,2)/(4,4)跑输且50x仅27/50"),
        "s_20cm_l1_lowopen": ("REJECT", "DEV靠推24笔门槛下杂毛虚高(7.46x)，OOS加进28笔均亏-0.36%(80bps)，净值从2.20x跌至1.80x，MDD飙至58.8%"),
        "s_1to2": ("REJECT", "DEV冻结点A_MLHot_M2在2025/2026 OOS零变化(3.27x->3.27x)，50x扰动OOS 0/50；3x量纲(±6/12/18)全线跑输OOS"),
        "s_2to3": ("REJECT", "DEV冻结点双切分OOS全线大跌(26 OOS 3.99x->3.20x, 25-26 6.41x->5.15x)，OOS误杀4笔均值+6.56%"),
        "s_3to4": ("REJECT", "DEV加分B_Lead1在2026 OOS唯一新增买点大亏-15.44%(2.87x->2.43x)，50x扰动双期0/50"),
        "s_4to5": ("REJECT", "DEV扣分A_Quad1_M4在2026 OOS误杀3笔100%胜率好票(均+3.89%，2.44x->2.18x)，50x扰动双期0/50"),
    }

    rows = []
    for sid in ("s_20cm_l2_inst", "s_20cm_l4_v11", "s_20cm_l1_lowopen"):
        r = j20[sid]
        bd, bo = r["base"]["dev"], r["base"]["oos"]
        dd, do = r["diag"]["dev"], r["diag"]["oos"]
        p50 = r["pert_50x"]
        v_flag, reason = verdicts[sid]
        rows.append({
            "sid": sid, "group": "20cm", "verdict": v_flag, "frozen_var": r["frozen_winner"],
            "split": "DEV25->OOS26",
            "base_dev": f"{bd['n']}/{bd['wr_pct']:.1f}%/{bd['avg_30bps_pct']:.2f}%/{bd['nav']:.3f}x(80b:{bd['nav_80bps']:.3f}x)/MDD{bd['mdd_pct']:.1f}%",
            "var_dev": f"{dd['n']}/{dd['wr_pct']:.1f}%/{dd['avg_30bps_pct']:.2f}%/{dd['nav']:.3f}x(80b:{dd['nav_80bps']:.3f}x)/MDD{dd['mdd_pct']:.1f}%",
            "base_oos": f"{bo['n']}/{bo['wr_pct']:.1f}%/{bo['avg_30bps_pct']:.2f}%/{bo['nav']:.3f}x(80b:{bo['nav_80bps']:.3f}x)/MDD{bo['mdd_pct']:.1f}%",
            "var_oos": f"{do['n']}/{do['wr_pct']:.1f}%/{do['avg_30bps_pct']:.2f}%/{do['nav']:.3f}x(80b:{do['nav_80bps']:.3f}x)/MDD{do['mdd_pct']:.1f}%",
            "diff_oos": f"-{r['diff_oos']['dropped']['n']}/+{r['diff_oos']['added']['n']}",
            "pert_both50": f"{p50['beat_both_80']}/50" if p50 else "N/A",
            "reason": reason,
        })

    for sid in ("s_1to2", "s_2to3", "s_3to4", "s_4to5"):
        r = j10[sid]
        v_flag, reason = verdicts[sid]
        for sp_lbl, f_key, d_ep, o_ep, aud_key, diff_o_key, p_key in [
            ("S1:DEV21-25->OOS26", "s1_frozen", "dev_2125", "oos_2026", "s1_audit", "diff_s1_oos", "s1_both80"),
            ("S2:DEV21-24->OOS25-26", "s2_frozen", "hist_2124", "oos_2526", "s2_audit", "diff_s2_oos", "s2_both80"),
        ]:
            bd, bo = r["base"][d_ep], r["base"][o_ep]
            dd, do = r[aud_key]["metrics"][d_ep], r[aud_key]["metrics"][o_ep]
            p50 = r[aud_key]["pert_50x"]
            rows.append({
                "sid": sid, "group": "10cm", "verdict": v_flag, "frozen_var": r[f_key],
                "split": sp_lbl,
                "base_dev": f"{bd['n']}/{bd['wr_pct']:.1f}%/{bd['avg_30bps_pct']:.2f}%/{bd['nav']:.2f}x(80b:{bd['nav_80bps']:.2f}x)/MDD{bd['mdd_pct']:.1f}%",
                "var_dev": f"{dd['n']}/{dd['wr_pct']:.1f}%/{dd['avg_30bps_pct']:.2f}%/{dd['nav']:.2f}x(80b:{dd['nav_80bps']:.2f}x)/MDD{dd['mdd_pct']:.1f}%",
                "base_oos": f"{bo['n']}/{bo['wr_pct']:.1f}%/{bo['avg_30bps_pct']:.2f}%/{bo['nav']:.2f}x(80b:{bo['nav_80bps']:.2f}x)/MDD{bo['mdd_pct']:.1f}%",
                "var_oos": f"{do['n']}/{do['wr_pct']:.1f}%/{do['avg_30bps_pct']:.2f}%/{do['nav']:.2f}x(80b:{do['nav_80bps']:.2f}x)/MDD{do['mdd_pct']:.1f}%",
                "diff_oos": f"-{r[aud_key][diff_o_key]['dropped']['n']}/+{r[aud_key][diff_o_key]['added']['n']}",
                "pert_both50": f"{p50[p_key]}/50" if p50 else "N/A",
                "reason": reason,
            })

    df_v = pd.DataFrame(rows)
    df_v.to_csv(OUT_DIR / "verdict_summary.csv", index=False)
    print(df_v[["sid", "split", "verdict", "frozen_var", "base_dev", "var_dev", "base_oos", "var_oos", "diff_oos", "pert_both50"]].to_string(index=False))


if __name__ == "__main__":
    main()
