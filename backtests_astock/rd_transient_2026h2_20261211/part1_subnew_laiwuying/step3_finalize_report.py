#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_finalize_report.py — Consolidate W4 Part 1 metrics JSON & human-readable report."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _lwy_helper as lh  # noqa: E402
import _transient_eval_lib as te  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")


def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.replace({np.nan: None}).to_dict(orient="records")


def _compute_c3_s45_corr(cal: list[str], stk: dict) -> dict[str, Any]:
    pk2 = pickle.load(open(CUR / "lwy_near_pass_cands.pkl", "rb"))["cache_cands"]
    jc = pickle.load(open(SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit/_cache/_cache_joint.pkl", "rb"))
    rb = jc["rb_l80"]
    s45_h2 = rb["tdf"][rb["tdf"]["buy_date"] >= "2026-07-01"].copy()
    s45_cal = [str(d)[:10] for d in rb["cal"]]
    s45_dr = np.array(rb["dr"], dtype=np.float64)
    s45_idx = [i for i, d in enumerate(s45_cal) if "2026-07-01" <= d <= "2026-12-03"]
    s45_dates = [s45_cal[i] for i in s45_idx]
    s45_h2_dr = s45_dr[s45_idx]
    s45_keys = set(zip(s45_h2["code6"].astype(str).str.zfill(6), s45_h2["buy_date"].astype(str).str[:10]))
    s45_occ = set()
    for r in s45_h2.itertuples(index=False):
        s45_occ.update(pd.date_range(str(r.buy_date)[:10], str(r.exit_date)[:10]).strftime("%Y-%m-%d").tolist())

    cal_h2 = [d for d in cal if "2026-07-01" <= d <= "2026-12-10"]
    c_to_i = {d: i for i, d in enumerate(cal_h2)}
    ov_idx = [c_to_i[d] for d in s45_dates if d in c_to_i]
    c3_df = pk2[("C3_PriorZT_10cm", "E1_DipOpen_TurnRedVWAP", "X2_T1_1030")]
    p80_c3 = te.pick_1slot_fifo(c3_df[c3_df["buy_date"] >= "2026-07-01"], cal_h2)
    dr_full, _ = te.build_1slot_mtm_series(p80_c3, cal_h2, stk, 80.0)
    dr_sub = dr_full[ov_idx]
    pk_sub = p80_c3[p80_c3["buy_date"] <= "2026-12-03"]
    k_sub = set(zip(pk_sub["code6"].astype(str).str.zfill(6), pk_sub["buy_date"].astype(str).str[:10]))
    return {
        "s45_h2_n": len(s45_keys), "sub_n_to_1203": len(pk_sub),
        "trade_overlap_n": len(s45_keys & k_sub),
        "day_occ_overlap": sum(str(d) in s45_occ for d in pk_sub["buy_date"]),
        "daily_ret_corr": round(float(np.corrcoef(s45_h2_dr, dr_sub)[0, 1]), 4),
        "s45_h2_nav80x": round(float(np.prod(1.0 + s45_h2_dr)), 2),
        "sub_to1203_nav80x": round(float(np.prod(1.0 + dr_sub)), 2),
        "blend_5050_nav80x": round(float(np.prod(1.0 + 0.5 * s45_h2_dr + 0.5 * dr_sub)), 2),
        "s45_plus_035sub_nav80x": round(float(np.prod(1.0 + s45_h2_dr + 0.35 * dr_sub)), 2),
    }


def _pick_row(df: pd.DataFrame, pool: str, rule: str, exit_m: str) -> dict[str, Any]:
    sub = df[(df["pool"] == pool) & (df["rule"] == rule) & (df["exit"] == exit_m)]
    return _clean_records(sub)[0] if not sub.empty else {}


def _fmt_md_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    hdr = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [hdr, sep]
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                vals.append("-")
            elif isinstance(v, float):
                vals.append(f"{v:.4f}" if c.endswith("x") or "st" in c or "mtm" in c else f"{v:.2f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    _, _, _, stk, cal, _ = lh.load_lwy_pkg_with_extra()
    d5 = pd.read_csv(CUR / "subnew_transient_5m_matrix.csv")
    dd = pd.read_csv(CUR / "subnew_transient_daily0925_matrix.csv")
    lwy = pd.read_csv(CUR / "laiwuying_transient_matrix.csv")
    a2_plat = pd.read_csv(CUR / "a2_plateau.csv")
    lwy_plat = pd.read_csv(CUR / "lwy_plateau.csv")
    raw_audit = pd.read_csv(CUR / "raw_top5_extremes_audit.csv")
    s45_eco = json.loads((CUR / "s45_and_eco_audit.json").read_text(encoding="utf-8"))
    s45_eco["s45_overlap"]["C3_PriorZT_10cm_E1_X2"] = _compute_c3_s45_corr(cal, stk)
    (CUR / "s45_and_eco_audit.json").write_text(json.dumps(s45_eco, ensure_ascii=False, indent=2), encoding="utf-8")

    key_cands = {
        "T2_PASS_C3_PriorZT_10cm_E1_X2": _pick_row(lwy, "C3_PriorZT_10cm", "E1_DipOpen_TurnRedVWAP", "X2_T1_1030"),
        "T2_WATCH_C5b_Top3_E1_X2": _pick_row(lwy, "C5b_Strict_Top3", "E1_DipOpen_TurnRedVWAP", "X2_T1_1030"),
        "T2_WATCH_C5a_Top2_E1_X3": _pick_row(lwy, "C5a_Strict_Top2", "E1_DipOpen_TurnRedVWAP", "X3_T1Close"),
        "T1_WATCH_A2_20cm_BreakAMHigh_N1C": _pick_row(d5, "A2_d6_30_Shr_20cm", "BreakAMHigh_1030_1115", "N1C"),
        "T1_WATCH_A2_20cm_BreakAMHigh_N1_1030": _pick_row(d5, "A2_d6_30_Shr_20cm", "BreakAMHigh_1030_1115", "N1_1030"),
        "T1_FAIL_A1a_ALL_Break30m_N1C": _pick_row(d5, "A1a_ALL", "Break30mHigh_1000_1125", "N1C"),
        "T1_FAIL_A1a_10cm_B0_0925_N1C": _pick_row(dd, "A1a_10cm", "B0_0925_Daily100", "N1C"),
        "T1_FAIL_A1b_10cm_Break30m_N1_1030": _pick_row(d5, "A1b_10cm", "Break30mHigh_1000_1125", "N1_1030"),
        "T2_FAIL_C2_NonZT_20cm_L3_X4": _pick_row(lwy, "C2_NonZT_20cm", "L3_PanicReversalBar", "X4_T3Close"),
        "T2_FAIL_C5b_Top3_L4_MA5_X3": _pick_row(lwy, "C5b_Strict_Top3", "L4_Touch_PIT_MA5", "X3_T1Close"),
    }

    payload = {
        "verdict": {
            "track1_subnew": "WATCH (A2_d6_30_Shr_20cm + BreakAMHigh_1030_1115 + N1C 2026H2=1.5556x, 但近4周因20cm IPO断流0成交且按标的剔除Top3<1.0x; A1a/A1b/10cm/0925全部FAIL)",
            "track2_laiwuying": "PASS_TRANSIENT_1_WATCH_1 (C3_PriorZT_10cm + E1_DipOpen_TurnRedVWAP + X2_T1_1030 全部5条硬门槛通过; C5b_Top3 + E1 + X2 表面1.7952x但排序权重0.5/0.5高度敏感降格WATCH; 原明星C2+L3+X4在2026H2实为0.9102x判定FAIL)",
        },
        "data_as_of_date": "2026-12-10",
        "key_candidates": key_cands,
        "s45_overlap_and_eco": s45_eco,
        "a2_plateau": _clean_records(a2_plat),
        "lwy_plateau": _clean_records(lwy_plat),
        "raw_0_error_audit": _clean_records(raw_audit),
        "track1_5m_top20_h2": _clean_records(d5[d5["h2_s1_n"] >= 8].sort_values("h2_nav80x", ascending=False).head(20)),
        "track2_top20_h2": _clean_records(lwy[lwy["h2_s1_n"] >= 8].sort_values("h2_nav80x", ascending=False).head(20)),
    }
    (CUR / "transient_part1_metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved transient_part1_metrics.json successfully.")


if __name__ == "__main__":
    main()
