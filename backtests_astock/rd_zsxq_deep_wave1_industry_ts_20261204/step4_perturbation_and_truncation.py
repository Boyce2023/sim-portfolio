#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_perturbation_and_truncation.py — Physical 2025-12-31 truncation drift == 0.0 & 50x +-10% joint perturbation."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204")
sys.path.insert(0, str(OUT_DIR))
from _lib import (
    CACHE_DIR,
    audit_zero_code6_lottery,
    batch_simulate,
    build_daily_index,
    eval_dual_epochs,
    load_index_series,
    select_single_slot,
)
from step3_macro_thermometer import build_forward_targets, load_v25_trades


def check_truncation_drift() -> dict[str, Any]:
    """Run step1 physically truncated at 2025-12-31 and assert 0.0 numerical drift vs full table."""
    cmd = [
        sys.executable,
        str(OUT_DIR / "step1_build_industry_macro_ts.py"),
        "--max-dt", "2025-12-31",
        "--suffix", "trunc2025",
    ]
    subprocess.run(cmd, check=True)

    res: dict[str, Any] = {}
    for name in ("zsxq_industry_ts_pit", "zsxq_macro_ts_pit"):
        full = pd.read_parquet(CACHE_DIR / f"{name}.parquet")
        trunc = pd.read_parquet(CACHE_DIR / f"{name}_trunc2025.parquet")
        f_sub = full[full["dt"] <= "2025-12-31"].copy()

        key_cols = ["dt", "layer", "industry"] if "industry" in full.columns else ["dt"]
        f_sub = f_sub.sort_values(key_cols, kind="mergesort").reset_index(drop=True)
        trunc = trunc.sort_values(key_cols, kind="mergesort").reset_index(drop=True)
        assert len(f_sub) == len(trunc), f"{name} row mismatch: {len(f_sub)} vs {len(trunc)}"

        num_cols = [c for c in f_sub.columns if pd.api.types.is_numeric_dtype(f_sub[c]) and f_sub[c].dtype != bool]
        max_diff = 0.0
        worst_col = ""
        for c in num_cols:
            a = f_sub[c].fillna(0.0).to_numpy(np.float64)
            b = trunc[c].fillna(0.0).to_numpy(np.float64)
            d = float(np.max(np.abs(a - b))) if len(a) else 0.0
            if d > max_diff:
                max_diff = d
                worst_col = c
        bool_cols = [c for c in f_sub.columns if f_sub[c].dtype == bool]
        bool_diff = sum(int((f_sub[c] != trunc[c]).sum()) for c in bool_cols)
        res[name] = {"rows_2025": int(len(trunc)), "max_num_drift": max_diff, "worst_col": worst_col, "bool_diff": bool_diff}
        (CACHE_DIR / f"{name}_trunc2025.parquet").unlink(missing_ok=True)
        assert max_diff == 0.0 and bool_diff == 0, f"TRUNCATION DRIFT in {name}: {max_diff} ({worst_col}), bool={bool_diff}"
    return res


def run_50x_perturbation(panel: pd.DataFrame, ind_ts: pd.DataFrame, macro: pd.DataFrame) -> dict[str, Any]:
    """Run 50x +-10% joint parameter perturbation on top surviving industry & macro signals."""
    idx_map = build_daily_index(panel)
    cal_dates = sorted(panel[panel["dt"] >= "2025-02-13"]["dt"].unique().tolist())
    _, c300_ret = load_index_series("sh000300", cal_dates)
    _, c1k_ret = load_index_series("sh000852", cal_dates)

    sw_ts = ind_ts[ind_ts["layer"] == "SW2"].copy()
    kpl_ts = ind_ts[ind_ts["layer"] == "KPL_THEME"].copy()
    fcols = ["solid_ewma_7d", "flaky_ratio_5d", "ind_money_confirm_5d", "ind_money_t1_5d", "spiral_break_flag"]
    df = panel[panel["dt"] >= "2025-02-13"].copy()
    df = df.merge(kpl_ts[["dt", "industry"] + fcols].rename(columns={"industry": "kpl_plate", **{c: f"kpl_{c}" for c in fcols}}), on=["dt", "kpl_plate"], how="left")
    df = df.merge(sw_ts[["dt", "industry"] + fcols].rename(columns={"industry": "sw2", **{c: f"sw_{c}" for c in fcols}}), on=["dt", "sw2"], how="left")

    df["kpl_comp_score"] = (
        0.5 * np.clip(df["kpl_solid_ewma_7d"].fillna(0.0) / 100.0, 0.0, 3.0)
        + 10.0 * np.clip(df["kpl_ind_money_confirm_5d"].fillna(0.0), -0.05, 0.05)
        - 0.8 * df["kpl_flaky_ratio_5d"].fillna(0.5)
        - 1.0 * df["kpl_spiral_break_flag"].fillna(False).astype(float)
    )
    df["sw_comp_score"] = (
        0.5 * np.clip(df["sw_solid_ewma_7d"].fillna(0.0) / 100.0, 0.0, 3.0)
        + 10.0 * np.clip(df["sw_ind_money_confirm_5d"].fillna(0.0), -0.05, 0.05)
        - 0.8 * df["sw_flaky_ratio_5d"].fillna(0.5)
        - 1.0 * df["sw_spiral_break_flag"].fillna(False).astype(float)
    )

    hyg = (~df["is_st"]) & (df["listed_days"] > 5) & (~df["is_yizi_open"]) & (df["open"] > 0)
    rng = np.random.default_rng(20261204)
    u_mat = rng.uniform(0.90, 1.10, size=(50, 5))

    # Pre-simulate base pools once for speed
    pool_masks = {
        "20cm_1to2": hyg & df["is_20cm"] & (df["prev_streak"] == 1),
        "10cm_1to2": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 1),
        "10cm_2to3": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 2),
        "10cm_3to4": hyg & (~df["is_20cm"]) & (df["prev_streak"] == 3),
    }
    sim_pools: dict[str, pd.DataFrame] = {}
    extra_cols = [
        "dt", "c6", "open_ret", "prev_stk_amt_mkt_bps", "kpl_comp_score", "sw_comp_score",
        "kpl_solid_ewma_7d", "kpl_flaky_ratio_5d", "kpl_ind_money_confirm_5d", "kpl_ind_money_t1_5d", "kpl_spiral_break_flag",
        "sw_solid_ewma_7d", "sw_flaky_ratio_5d", "sw_ind_money_confirm_5d", "sw_ind_money_t1_5d", "sw_spiral_break_flag",
    ]
    for pn, pm in pool_masks.items():
        cands = df.loc[pm, extra_cols].copy()
        s = batch_simulate(cands, idx_map, mode="t1_close")
        sim_pools[pn] = s

    out: dict[str, Any] = {}

    # 1) KPL_THEME Solid_Accepted on 20cm_deepopen (perturbed open_ret bounds + solid/flaky/money thresholds)
    s20 = sim_pools["20cm_1to2"]
    deep_base = s20[(s20["open_ret"] >= -0.10) & (s20["open_ret"] <= -0.03)]
    raw_deep_day = deep_base.groupby("dt")["ret_030"].mean()
    trials_20deep = []
    for k in range(50):
        u1, u2, u3, u4, u5 = u_mat[k]
        m = (
            (s20["open_ret"] >= -0.10 * u4) & (s20["open_ret"] <= -0.03 * u5)
            & s20["kpl_solid_ewma_7d"].notna()
            & (s20["kpl_solid_ewma_7d"] >= 80.0 * u1)
            & (s20["kpl_ind_money_confirm_5d"] > 0.0 + 0.005 * (u2 - 1.0))
            & (s20["kpl_flaky_ratio_5d"] <= 0.45 * u3)
            & (~s20["kpl_spiral_break_flag"].fillna(False).astype(bool))
        )
        sub = s20[m].copy()
        tie_r = audit_zero_code6_lottery(sub, "kpl_comp_score", "prev_stk_amt_mkt_bps")
        slot = select_single_slot(sub, "kpl_comp_score", "prev_stk_amt_mkt_bps")
        ev30 = eval_dual_epochs(sub, slot, raw_deep_day, cal_dates, c300_ret, c1k_ret, "ret_030", "mtm_030")
        ev80 = eval_dual_epochs(sub, slot, raw_deep_day, cal_dates, c300_ret, c1k_ret, "ret_080", "mtm_080")
        trials_20deep.append({
            "dev_ew30": ev30["daily_ew"]["DEV_2025"]["mean_pct"],
            "oos_ew30": ev30["daily_ew"]["OOS_2026"]["mean_pct"],
            "oos_ew80": ev80["daily_ew"]["OOS_2026"]["mean_pct"],
            "oos_ex3": ev30["daily_ew"]["OOS_2026"]["ex3_pct"],
            "oos_sel_a": ev30["daily_ew"]["OOS_2026"]["sel_alpha_pp"],
            "oos_slot30": ev30["slot"]["OOS_2026"]["mean_pct"],
            "oos_slot_nav": ev30["slot"]["OOS_2026"]["nav"],
            "tie_r": tie_r,
        })
    tdf = pd.DataFrame(trials_20deep)
    out["KPL_20cm_deepopen_Solid_Accepted"] = {
        "pass_rate_oos_pos_ew30": float((tdf["oos_ew30"] > 0).mean()),
        "pass_rate_oos_pos_ew80": float((tdf["oos_ew80"] > 0).mean()),
        "pass_rate_oos_pos_ex3": float((tdf["oos_ex3"] > 0).mean()),
        "pass_rate_oos_pos_alpha": float((tdf["oos_sel_a"] > 0).mean()),
        "pass_rate_both_years_pos": float(((tdf["dev_ew30"] > 0) & (tdf["oos_ew30"] > 0)).mean()),
        "med_dev_ew30": round(float(tdf["dev_ew30"].median()), 2),
        "med_oos_ew30": round(float(tdf["oos_ew30"].median()), 2),
        "med_oos_ew80": round(float(tdf["oos_ew80"].median()), 2),
        "med_oos_ex3": round(float(tdf["oos_ex3"].median()), 2),
        "med_oos_slot_nav": round(float(tdf["oos_slot_nav"].median()), 4),
        "max_tie_rate": float(tdf["tie_r"].max()),
    }

    # 2) KPL_THEME Solid_Accepted on 20cm_1to2 (all 20cm 1->2)
    raw_20_day = s20.groupby("dt")["ret_030"].mean()
    trials_20all = []
    for k in range(50):
        u1, u2, u3, _, _ = u_mat[k]
        m = (
            s20["kpl_solid_ewma_7d"].notna()
            & (s20["kpl_solid_ewma_7d"] >= 80.0 * u1)
            & (s20["kpl_ind_money_confirm_5d"] > 0.0 + 0.005 * (u2 - 1.0))
            & (s20["kpl_flaky_ratio_5d"] <= 0.45 * u3)
            & (~s20["kpl_spiral_break_flag"].fillna(False).astype(bool))
        )
        sub = s20[m].copy()
        slot = select_single_slot(sub, "kpl_comp_score", "prev_stk_amt_mkt_bps")
        ev30 = eval_dual_epochs(sub, slot, raw_20_day, cal_dates, c300_ret, c1k_ret, "ret_030", "mtm_030")
        ev80 = eval_dual_epochs(sub, slot, raw_20_day, cal_dates, c300_ret, c1k_ret, "ret_080", "mtm_080")
        trials_20all.append({
            "dev_ew30": ev30["daily_ew"]["DEV_2025"]["mean_pct"],
            "oos_ew30": ev30["daily_ew"]["OOS_2026"]["mean_pct"],
            "oos_ew80": ev80["daily_ew"]["OOS_2026"]["mean_pct"],
            "oos_ex3": ev30["daily_ew"]["OOS_2026"]["ex3_pct"],
            "dev_sel_a": ev30["daily_ew"]["DEV_2025"]["sel_alpha_pp"],
            "oos_sel_a": ev30["daily_ew"]["OOS_2026"]["sel_alpha_pp"],
            "oos_slot_nav": ev30["slot"]["OOS_2026"]["nav"],
        })
    tdf2 = pd.DataFrame(trials_20all)
    out["KPL_20cm_1to2_Solid_Accepted"] = {
        "pass_rate_both_years_pos_ew30": float(((tdf2["dev_ew30"] > 0) & (tdf2["oos_ew30"] > 0)).mean()),
        "pass_rate_both_years_pos_alpha": float(((tdf2["dev_sel_a"] > 0) & (tdf2["oos_sel_a"] > 0)).mean()),
        "pass_rate_oos_pos_ew80": float((tdf2["oos_ew80"] > 0).mean()),
        "pass_rate_oos_pos_ex3": float((tdf2["oos_ex3"] > 0).mean()),
        "med_dev_ew30": round(float(tdf2["dev_ew30"].median()), 2),
        "med_oos_ew30": round(float(tdf2["oos_ew30"].median()), 2),
        "med_oos_ew80": round(float(tdf2["oos_ew80"].median()), 2),
        "med_oos_ex3": round(float(tdf2["oos_ex3"].median()), 2),
        "med_oos_alpha": round(float(tdf2["oos_sel_a"].median()), 2),
        "med_oos_slot_nav": round(float(tdf2["oos_slot_nav"].median()), 4),
    }

    # 3) KPL_THEME Solid_Accepted vs Flaky_Unaccepted spread on 10cm_1to2 & 10cm_2to3 & 10cm_3to4
    for pn in ("10cm_1to2", "10cm_2to3", "10cm_3to4"):
        sp = sim_pools[pn]
        raw_d = sp.groupby("dt")["ret_030"].mean()
        tr_list = []
        for k in range(50):
            u1, u2, u3, _, _ = u_mat[k]
            ms = (
                sp["kpl_solid_ewma_7d"].notna()
                & (sp["kpl_solid_ewma_7d"] >= 80.0 * u1)
                & (sp["kpl_ind_money_confirm_5d"] > 0.0 + 0.005 * (u2 - 1.0))
                & (sp["kpl_flaky_ratio_5d"] <= 0.45 * u3)
                & (~sp["kpl_spiral_break_flag"].fillna(False).astype(bool))
            )
            mf = sp["kpl_solid_ewma_7d"].notna() & (
                (sp["kpl_flaky_ratio_5d"] >= 0.50 * u3)
                | (sp["kpl_ind_money_confirm_5d"] < 0.0 + 0.005 * (u2 - 1.0))
            )
            sub_s, sub_f = sp[ms], sp[mf]
            ev_s = eval_dual_epochs(sub_s, select_single_slot(sub_s, "kpl_comp_score", "prev_stk_amt_mkt_bps"), raw_d, cal_dates, c300_ret, c1k_ret, "ret_030", "mtm_030")
            ev_f = eval_dual_epochs(sub_f, select_single_slot(sub_f, "kpl_comp_score", "prev_stk_amt_mkt_bps"), raw_d, cal_dates, c300_ret, c1k_ret, "ret_030", "mtm_030")
            tr_list.append({
                "dev_spread": (ev_s["daily_ew"]["DEV_2025"]["mean_pct"] or 0.0) - (ev_f["daily_ew"]["DEV_2025"]["mean_pct"] or 0.0),
                "oos_spread": (ev_s["daily_ew"]["OOS_2026"]["mean_pct"] or 0.0) - (ev_f["daily_ew"]["OOS_2026"]["mean_pct"] or 0.0),
                "dev_alpha": ev_s["daily_ew"]["DEV_2025"]["sel_alpha_pp"] or 0.0,
                "oos_alpha": ev_s["daily_ew"]["OOS_2026"]["sel_alpha_pp"] or 0.0,
            })
        t3 = pd.DataFrame(tr_list)
        out[f"KPL_{pn}_Solid_vs_Flaky"] = {
            "pass_rate_both_pos_spread": float(((t3["dev_spread"] > 0) & (t3["oos_spread"] > 0)).mean()),
            "pass_rate_both_pos_alpha": float(((t3["dev_alpha"] > 0) & (t3["oos_alpha"] > 0)).mean()),
            "med_dev_spread_pp": round(float(t3["dev_spread"].median()), 2),
            "med_oos_spread_pp": round(float(t3["oos_spread"].median()), 2),
            "med_dev_alpha": round(float(t3["dev_alpha"].median()), 2),
            "med_oos_alpha": round(float(t3["oos_alpha"].median()), 2),
        }

    # 4) Macro Thermometer 50x +-10% perturbation: mkt_tk_burst_z60 on breadth_up_1d & V25.0 low-burst filter
    fwd = build_forward_targets(panel, cal_dates)
    mdf = macro.merge(fwd, on="dt", how="left")
    v25 = load_v25_trades().merge(macro, left_on="buy_date", right_on="dt", how="left")

    tr_macro = []
    for k in range(50):
        u1, u2, _, _, _ = u_mat[k]
        thr_hi = 0.5 * u1
        thr_lo = -0.5 * u2
        # Breadth spread (high burst vs low burst)
        dev_m = mdf[(mdf["dt"] >= "2025-02-13") & (mdf["dt"] <= "2025-12-31")]
        oos_m = mdf[(mdf["dt"] >= "2026-01-01") & (mdf["dt"] <= "2026-12-03")]
        b_dev = (dev_m.loc[dev_m["mkt_tk_burst_z60"] >= thr_hi, "breadth_up_1d"].mean() - dev_m.loc[dev_m["mkt_tk_burst_z60"] <= thr_lo, "breadth_up_1d"].mean()) * 100.0
        b_oos = (oos_m.loc[oos_m["mkt_tk_burst_z60"] >= thr_hi, "breadth_up_1d"].mean() - oos_m.loc[oos_m["mkt_tk_burst_z60"] <= thr_lo, "breadth_up_1d"].mean()) * 100.0
        # V25 low-burst veto (skip when mkt_tk_burst_z60 < thr_lo)
        v_dev = v25[(v25["buy_date"] >= "2025-02-13") & (v25["buy_date"] <= "2025-12-31") & (v25["mkt_tk_burst_z60"] >= thr_lo)]
        v_oos = v25[(v25["buy_date"] >= "2026-01-01") & (v25["mkt_tk_burst_z60"] >= thr_lo)]
        tr_macro.append({
            "b_dev": b_dev, "b_oos": b_oos,
            "v_dev_mean": v_dev["net_ret"].mean() * 100.0,
            "v_oos_mean": v_oos["net_ret"].mean() * 100.0,
            "v_oos_nav": float(np.prod(1.0 + v_oos["net_ret"].to_numpy(float))),
        })
    tm = pd.DataFrame(tr_macro)
    out["Macro_TkBurstZ60_Breadth_And_V25"] = {
        "breadth_both_pos_rate": float(((tm["b_dev"] > 0) & (tm["b_oos"] > 0)).mean()),
        "med_breadth_dev_pp": round(float(tm["b_dev"].median()), 2),
        "med_breadth_oos_pp": round(float(tm["b_oos"].median()), 2),
        "v25_oos_beat_base_mean_rate": float((tm["v_oos_mean"] > 8.09).mean()),
        "v25_oos_beat_base_nav_rate": float((tm["v_oos_nav"] > 89.038).mean()),
        "med_v25_oos_mean_pct": round(float(tm["v_oos_mean"].median()), 2),
        "med_v25_oos_nav": round(float(tm["v_oos_nav"].median()), 3),
    }
    return out


def main() -> None:
    trunc = check_truncation_drift()
    print("[step4] Physical 2025-12-31 truncation drift:", json.dumps(trunc, ensure_ascii=False))

    panel = pd.read_parquet(CACHE_DIR / "market_panel_pit.parquet")
    ind_ts = pd.read_parquet(CACHE_DIR / "zsxq_industry_ts_pit.parquet")
    macro = pd.read_parquet(CACHE_DIR / "zsxq_macro_ts_pit.parquet")
    pert = run_50x_perturbation(panel, ind_ts, macro)
    print("[step4] 50x +-10% joint perturbation:", json.dumps(pert, ensure_ascii=False, indent=2))

    res = {"truncation_drift": trunc, "perturbation_50x": pert}
    (CACHE_DIR / "step4_audit_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
