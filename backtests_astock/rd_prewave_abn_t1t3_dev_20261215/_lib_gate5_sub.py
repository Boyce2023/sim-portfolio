#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_gate5_sub.py — Placement (iii) standalone & V3 5-core subaccount blend evaluator."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
T4_DIR = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
W4D_DIR = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
for _p in (T4_DIR, W4D_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _v3_redteam_lib import sim_unmasked_portfolio  # noqa: E402
from _w4d_eval_engine import compute_perf_stats, eval_subaccount_dr  # noqa: E402


def _prep_pw_leg(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sig_date"] = out["orig_sig_date"].astype(str).str[:10]
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["exit_date"] = out["exit_date"].astype(str).str[:10]
    out["code6"] = out["code6"].astype(str).str.zfill(6)
    out["score"] = out["t_amt_yi"].astype(float)
    return out


def eval_placement3_subaccount(
    pw_dfs: dict[str, pd.DataFrame],
    cal_full: list[str],
    c3_map: dict[str, float],
    cal_h: list[str],
    cal_l: list[str],
    s6_base_res: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    v3_rd = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
    legs = {
        "V3_Abn_1s": (_norm_tr(v3_rd / "track2_abn_m5b/abn_combo/opt_trades.parquet"), 1),
        "V3_Y5_2s": (_norm_tr(v3_rd / "track1_y4a_y5/y5/opt_trades.parquet"), 2),
        "V3_Y4a_1s": (_norm_tr(v3_rd / "track1_y4a_y5/y4a/opt_trades.parquet"), 1),
        "V3_M5b_1s": (_norm_tr(v3_rd / "track2_abn_m5b/m5b/opt_trades.parquet"), 1),
        "V3_C1_2s": (_norm_tr(v3_rd / "track3_20cm_4b/c1_deepdip/opt_trades.parquet"), 2),
        "PW_RB_Core_1s": (_prep_pw_leg(pw_dfs["RB_Core_PW12_3_5B_1.3T_WC5"]), 1),
        "PW_RB_Wide_1s": (_prep_pw_leg(pw_dfs["RB_Wide_PWAll_3_5B_1.3T_WC5"]), 1),
        "PW_RA_Core_1s": (_prep_pw_leg(pw_dfs["RA_Core_PW12_3_5B_1.3T_WC5"]), 1),
        "PW_RA_Wide_1s": (_prep_pw_leg(pw_dfs["RA_Wide_PWAll_3_5B_1.3T_WC5"]), 1),
        "PW_RA_Core_2s": (_prep_pw_leg(pw_dfs["RA_Core_PW12_3_5B_1.3T_WC5"]), 2),
        "PW_RA_Wide_2s": (_prep_pw_leg(pw_dfs["RA_Wide_PWAll_3_5B_1.3T_WC5"]), 2),
    }
    sub5_wts = [("V3_Abn_1s", 0.25), ("V3_Y5_2s", 0.20), ("V3_Y4a_1s", 0.20), ("V3_M5b_1s", 0.15), ("V3_C1_2s", 0.20)]
    ports = {
        "00_Sub5_V3_Base": sub5_wts,
        "01_Sub6_Plus10_RA_Core": [(k, w * 0.90) for k, w in sub5_wts] + [("PW_RA_Core_1s", 0.10)],
        "02_Sub6_Plus15_RA_Core": [(k, w * 0.85) for k, w in sub5_wts] + [("PW_RA_Core_1s", 0.15)],
        "03_Sub6_Plus10_RA_Wide": [(k, w * 0.90) for k, w in sub5_wts] + [("PW_RA_Wide_1s", 0.10)],
        "04_Sub6_Plus10_RB_Core": [(k, w * 0.90) for k, w in sub5_wts] + [("PW_RB_Core_1s", 0.10)],
        "05_PW_RA_Core_1s_Only": [("PW_RA_Core_1s", 1.0)],
        "06_PW_RA_Wide_1s_Only": [("PW_RA_Wide_1s", 1.0)],
        "07_PW_RB_Core_1s_Only": [("PW_RB_Core_1s", 1.0)],
        "08_PW_RA_Wide_2s_Only": [("PW_RA_Wide_2s", 1.0)],
    }
    rows, corr_rows = [], []
    for win, lo, hi in [("E25_26", "2025-01-01", "2026-12-11"), ("E26", "2026-01-01", "2026-12-11"), ("E26H2", "2026-07-01", "2026-12-11"), ("ALL_5Y", "2021-11-01", "2026-12-11")]:
        for pn, wts in ports.items():
            r = sim_unmasked_portfolio(legs, wts, cal_full, c3_map, lo=lo, hi=hi, fees=(80.0, 120.0, 150.0))
            f80, f120, f150 = r["by_fee"][80], r["by_fee"][120], r["by_fee"][150]
            rows.append({
                "window": win, "portfolio": pn, "nav80": f80["nav"], "nav120": f120["nav"], "nav150": f150["nav"],
                "mdd120%": f120["mdd%"], "sharpe120": f120["sharpe"], "ex300_120": f120["ex300"],
                "y25_120": f120["y25"], "y26h1_120": f120["y26h1"], "y26h2_120": f120["y26h2"], "pos_m": f120["pos_months"],
            })
    # Dual-pocket 90% S6_Baseline + 10% Sub on exact cal_l & cal_h
    for pn in ("00_Sub5_V3_Base", "01_Sub6_Plus10_RA_Core", "02_Sub6_Plus15_RA_Core", "03_Sub6_Plus10_RA_Wide", "04_Sub6_Plus10_RB_Core", "05_PW_RA_Core_1s_Only"):
        wts = ports[pn]
        for fee in (80.0, 120.0):
            fk = int(fee)
            dr_sh = eval_subaccount_dr(legs, wts, cal_h, fee)
            dr_sl = eval_subaccount_dr(legs, wts, cal_l, fee)
            for tag_w, cw, sr, bdr in [("M2", cal_h, s6_base_res[f"h_{fk}"], dr_sh), ("M3", cal_l, s6_base_res[f"l_{fk}"], dr_sl)]:
                mix_dr = 0.90 * sr["dr"] + 0.10 * bdr
                st = compute_perf_stats(cw, mix_dr, sr["c300"], cw[0], cw[-1])
                rows.append({
                    "window": f"Dual90S6_10Sub_{tag_w}_f{fk}", "portfolio": pn,
                    "nav80": st["nav"] if fk == 80 else np.nan, "nav120": st["nav"] if fk == 120 else np.nan,
                    "nav150": np.nan, "mdd120%": st["mdd%"], "sharpe120": st["sharpe"],
                    "ex300_120": st["ex300_x"], "y25_120": np.nan, "y26h1_120": np.nan, "y26h2_120": np.nan, "pos_m": f"{st['pos_m']}/{st['tot_m']}",
                })
    # Daily return correlation in E25_26 against Sub5 legs + S6_Baseline
    corr_wts = sub5_wts + [("PW_RA_Core_1s", 1.0), ("PW_RA_Wide_1s", 1.0), ("PW_RB_Core_1s", 1.0)]
    dr_map = {k: eval_subaccount_dr(legs, [(k, 1.0)], cal_l, 120.0) for k, _ in corr_wts}
    dr_map["S6_Baseline"] = s6_base_res["l_120"]["dr"]
    cm = pd.DataFrame(dr_map).corr().round(4)
    cm.insert(0, "leg", cm.index)
    return pd.DataFrame(rows), cm.reset_index(drop=True)
