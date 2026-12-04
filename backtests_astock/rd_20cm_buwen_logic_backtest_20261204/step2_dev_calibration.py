#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_dev_calibration.py — Strictly <= 2025-12-31 DEV evaluation of B0, B1(A), B2(C), B3(D), B4(B), B_ALL & LOO."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _buwen_scorer as bs  # noqa: E402
import _metrics_lib as ml  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"


def eval_cfg(p1_dev: pd.DataFrame, name: str, act: set[str], thr: float, cal_dates: list[str], csi300: dict, csi1000: dict, drops: set[str] | None = None, hp: str = "d3") -> None:
    res = bs.compute_buwen_scores(p1_dev, params={"thr": thr}, active_logics=act, drops=drops)
    p1_dev = p1_dev.copy()
    p1_dev["sc"] = res["total"]
    sub = p1_dev[p1_dev["sc"] >= thr]
    r5y = ml.simulate_single_slot(sub, "sc", "stk_amt_mkt_bps", hp, "2021-01-01", "2025-12-31", cal_dates, csi300, csi1000)
    r25 = ml.simulate_single_slot(sub, "sc", "stk_amt_mkt_bps", hp, "2025-02-13", "2025-12-31", cal_dates, csi300, csi1000)
    print(f"  {name:24s} ({hp}) | 21-25: n={r5y['n']:3d} win={r5y['slot_win_pct']:5.1f}% mean={r5y['slot_mean_pct']:+6.2f}% nav={r5y['slot_nav']:6.2f}x mdd={r5y['slot_mdd_pct']:5.1f}% ew={r5y['ew_mean_pct']:+6.2f}% | 25Z: n={r25['n']:2d} win={r25['slot_win_pct']:5.1f}% mean={r25['slot_mean_pct']:+6.2f}% nav={r25['slot_nav']:5.2f}x ew={r25['ew_mean_pct']:+6.2f}%")


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "pool_buwen_20cm.parquet")
    df = df[df["dt"] <= "2025-12-31"].copy()
    csi300 = {k: float(v) for k, v in json.loads(IDX_CACHE.read_text())["sh000300"].items()}
    csi1000 = json.loads((CACHE_DIR / "csi1000_daily.json").read_text())
    cal_dates = sorted(df["dt"].unique().tolist())

    hyg_p1 = (
        df["prev_is_zt"].eq(True) & (~df["prev_is_st"].eq(True)) & (df["prev_listed_days"].fillna(0) > 20)
        & (~df["is_yizi_open"].eq(True)) & (~df["prev_zdjk_active"].eq(True))
        & (~df["prev_halt_10d"].eq(True)) & (~df["prev_reg_letter_10d"].eq(True)) & (~df["reg_pre"].eq(True))
    )
    p1 = df.loc[hyg_p1].copy()
    p1["inst_net"] = p1["prev_lhb_inst_net_yi"].fillna(0.0)
    b0 = p1[p1["inst_net"] >= 0.8].copy()

    for hp in ("t1", "d3"):
        print(f"\n=== Track 1A: All Clean 20cm ZT DEV (<=2025-12-31) [{hp}] ===")
        r0_5y = ml.simulate_single_slot(b0, "inst_net", "stk_amt_mkt_bps", hp, "2021-01-01", "2025-12-31", cal_dates, csi300, csi1000)
        r0_25 = ml.simulate_single_slot(b0, "inst_net", "stk_amt_mkt_bps", hp, "2025-02-13", "2025-12-31", cal_dates, csi300, csi1000)
        print(f"  {'B0_Inst08_Mech':24s} ({hp}) | 21-25: n={r0_5y['n']:3d} win={r0_5y['slot_win_pct']:5.1f}% mean={r0_5y['slot_mean_pct']:+6.2f}% nav={r0_5y['slot_nav']:6.2f}x mdd={r0_5y['slot_mdd_pct']:5.1f}% ew={r0_5y['ew_mean_pct']:+6.2f}% | 25Z: n={r0_25['n']:2d} win={r0_25['slot_win_pct']:5.1f}% mean={r0_25['slot_mean_pct']:+6.2f}% nav={r0_25['slot_nav']:5.2f}x ew={r0_25['ew_mean_pct']:+6.2f}%")

        # Unfiltered All 20cm ZT (pick highest turnover core)
        r_all = ml.simulate_single_slot(p1, "stk_amt_mkt_bps", "stk_amt_mkt_bps", hp, "2021-01-01", "2025-12-31", cal_dates, csi300, csi1000)
        r_all25 = ml.simulate_single_slot(p1, "stk_amt_mkt_bps", "stk_amt_mkt_bps", hp, "2025-02-13", "2025-12-31", cal_dates, csi300, csi1000)
        print(f"  {'Raw_Pool1_TopAmt':24s} ({hp}) | 21-25: n={r_all['n']:3d} win={r_all['slot_win_pct']:5.1f}% mean={r_all['slot_mean_pct']:+6.2f}% nav={r_all['slot_nav']:6.2f}x mdd={r_all['slot_mdd_pct']:5.1f}% ew={r_all['ew_mean_pct']:+6.2f}% | 25Z: n={r_all25['n']:2d} win={r_all25['slot_win_pct']:5.1f}% mean={r_all25['slot_mean_pct']:+6.2f}% nav={r_all25['slot_nav']:5.2f}x ew={r_all25['ew_mean_pct']:+6.2f}%")

        eval_cfg(p1, "B1_LogicA_Only", {"A"}, 0.5, cal_dates, csi300, csi1000, hp=hp)
        eval_cfg(p1, "B2_LogicC_Only", {"C"}, 0.5, cal_dates, csi300, csi1000, hp=hp)
        eval_cfg(p1, "B3_LogicD_Only", {"D"}, 2.5, cal_dates, csi300, csi1000, hp=hp)
        eval_cfg(p1, "B4_LogicB_Only", {"B"}, 0.5, cal_dates, csi300, csi1000, hp=hp)
        for thr_v in [2.5, 3.5, 4.5, 5.5, 6.5]:
            eval_cfg(p1, f"B_ALL_thr={thr_v}", {"A", "B", "C", "D"}, thr_v, cal_dates, csi300, csi1000, hp=hp)

    print("\n=== Track 1B: Overlay on Inst>=0.8yi Sub-Pool (<=2025-12-31) ===")
    for hp in ("t1", "d3"):
        eval_cfg(b0, "B0+A_BearFilter", {"A"}, -1.0, cal_dates, csi300, csi1000, hp=hp)
        eval_cfg(b0, "B0+ALL_thr=2.0", {"A", "B", "C", "D"}, 2.0, cal_dates, csi300, csi1000, hp=hp)
        eval_cfg(b0, "B0+ALL_thr=4.0", {"A", "B", "C", "D"}, 4.0, cal_dates, csi300, csi1000, hp=hp)


if __name__ == "__main__":
    main()
