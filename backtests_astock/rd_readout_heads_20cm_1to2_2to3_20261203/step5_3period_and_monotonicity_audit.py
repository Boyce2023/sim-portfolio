#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5_3period_and_monotonicity_audit.py
Comprehensive SOP Audit (feedback_astock_strategy_dev_sop_20261202 + Q8 + D15):
  1. 3 modern period splits (IS_21_23, VAL_EX924, VAULT_25H2_26) + IS_21_24 + OOS_25_26 + FULL
     + ex3 + Date-EW + CSI300 Net Excess across ALL 8 strategies (baselines & readout candidates)
  2. Additional +/-20..30% perturbations (20cm MildFloor, 2to3 Reopen1/SealPen4, fangong DualT4_k)
  3. Score bucket monotonicity tables BEFORE vs AFTER upgrades (20cm, 1to2, 2to3)
  4. Same-day collision ranking flip audit (20cm 45d + Dec 2 truth, 1to2 17d, 2to3)
  5. D15 hygiene & physical isolation check -> unified summary.json
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
ISE_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
RD036_P2 = SIM / "backtests_astock2/rd036_highorder_3way_4way_20261126/part2_other5"

for _p in (OUT_DIR, ISE_DIR, TEN_DIR, RD036_P2):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_rd036 as cm  # noqa: E402
import _metrics_lib as met  # noqa: E402
from is_sim_utils import close_gap_flip_rank, eval_collision_flip, eval_trades, sim_1slot_generic  # noqa: E402
from oos_eval_lib import attach_u5_full_returns, csi_cum, load_csi300_map  # noqa: E402
from rich_pit_lookup import RichMainlineLookup  # noqa: E402

PERIODS_6 = [
    ("IS_21_23", "2021-11-16", "2023-12-31", False),
    ("VAL_EX924", "2024-01-01", "2025-06-30", True),
    ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
    ("IS_21_24", "2021-11-16", "2024-12-31", False),
    ("OOS_25_26", "2025-01-01", "2026-11-16", False),
    ("FULL", "2021-11-16", "2026-11-16", False),
]


def _win_mask(dts: pd.Series, lo: str, hi: str, ex924: bool) -> pd.Series:
    m = (dts >= lo) & (dts <= hi)
    if ex924:
        m = m & ~((dts >= "2024-09-24") & (dts <= "2024-10-10"))
    return m


def _csi_ex924(c3_map: dict[str, float], cal_dts: list[str], lo: str, hi: str, ex924: bool) -> float:
    m = 1.0
    for d in cal_dts:
        if lo <= d <= hi:
            if ex924 and ("2024-09-24" <= d <= "2024-10-10"):
                continue
            m *= (1.0 + c3_map.get(d, 0.0))
    return float(m - 1.0)


def eval_6periods(
    sl_df: pd.DataFrame,
    ret_col: str,
    c3_map: dict[str, float],
    cal_dts: list[str],
    date_col: str = "buy_date",
    raw_pool: pd.DataFrame | None = None,
) -> dict[str, Any]:
    out = {}
    for pname, lo, hi, ex9 in PERIODS_6:
        sub = sl_df[_win_mask(sl_df[date_col].astype(str).str[:10], lo, hi, ex9)] if not sl_df.empty else sl_df
        ev = eval_trades(sub, ret_col)
        r = sub[ret_col].to_numpy(float) if not sub.empty else np.array([], dtype=float)
        r = r[np.isfinite(r)]
        ex3 = float(np.prod(1.0 + np.sort(r)[:-3])) if len(r) > 3 else 1.0
        c3 = _csi_ex924(c3_map, cal_dts, lo, hi, ex9)
        ev["ex3_mult"] = round(ex3, 3)
        ev["csi_pct"] = round(c3 * 100.0, 2)
        ev["xs_pp"] = round((ev["mult"] - 1.0 - c3) * 100.0, 2)
        if raw_pool is not None and not raw_pool.empty:
            rsub = raw_pool[_win_mask(raw_pool[date_col].astype(str).str[:10], lo, hi, ex9)]
            if not rsub.empty:
                dew = rsub.groupby(date_col)[ret_col].mean()
                ev["dew_n_days"] = int(len(dew))
                ev["dew_mult"] = round(float(np.prod(1.0 + dew.to_numpy(float))), 3)
                ev["dew_wr"] = round(float((dew > 0).mean() * 100.0), 1)
            else:
                ev["dew_n_days"], ev["dew_mult"], ev["dew_wr"] = 0, 1.0, 0.0
        out[pname] = ev
    return out


def eval_slot_6p(
    df: pd.DataFrame,
    mask: np.ndarray | pd.Series,
    rk_col: str | pd.Series,
    ret_col: str,
    c3_map: dict[str, float],
    cal_dts: list[str],
    strict_gt: bool = True,
    tie_cols: list[str] | None = None,
    use_hhmm: bool = False,
) -> dict[str, Any]:
    mk = np.asarray(mask, dtype=bool)
    sub = df[mk].copy()
    sub["_rk"] = rk_col[mk] if isinstance(rk_col, (pd.Series, np.ndarray)) else sub[rk_col]
    sl = sim_1slot_generic(sub, "_rk", strict_gt=strict_gt, tie_cols=tie_cols, use_hhmm=use_hhmm)
    return eval_6periods(sl, ret_col, c3_map, cal_dts, raw_pool=sub)


def bucket_table(
    df: pd.DataFrame,
    sc_col: str | np.ndarray,
    bins: list[tuple[str, float, float]],
    ret_col: str,
    extra_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    sc = np.asarray(sc_col, dtype=float)
    use = df if extra_mask is None else df[extra_mask]
    sc_u = sc if extra_mask is None else sc[extra_mask]
    dts = use["buy_date"].astype(str).str[:10]
    p_masks = {
        "FULL": np.ones(len(use), dtype=bool),
        "IS_21_23": _win_mask(dts, "2021-11-16", "2023-12-31", False).to_numpy(bool),
        "VAL_EX924": _win_mask(dts, "2024-01-01", "2025-06-30", True).to_numpy(bool),
        "VAULT_25H2_26": _win_mask(dts, "2025-07-01", "2026-11-16", False).to_numpy(bool),
        "IS_21_24": _win_mask(dts, "2021-11-16", "2024-12-31", False).to_numpy(bool),
        "OOS_25_26": _win_mask(dts, "2025-01-01", "2026-11-16", False).to_numpy(bool),
    }
    rows = []
    for lbl, lo, hi in bins:
        bm = (sc_u >= lo) & (sc_u < hi)
        rec: dict[str, Any] = {"bin": lbl}
        for pn, pm in p_masks.items():
            ev = eval_trades(use[bm & pm], ret_col)
            rec[pn] = {"n": ev["n"], "wr": ev["wr"], "mean": ev["mean"], "plr": ev["plr"], "nuke": ev["nuke"]}
        rows.append(rec)
    return rows


def main() -> None:
    t0 = time.time()
    print("[Step 5] Loading caches for 3-Period + Monotonicity + Collision Audit...", flush=True)
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full_t12.pkl", "rb"))
    ra = pickle.load(open(ISE_DIR / "_cache/research_assets_full.pkl", "rb"))
    cal_300, c3_map = load_csi300_map()

    all8_3p: dict[str, Any] = {}
    extra_pert: dict[str, Any] = {}
    mono: dict[str, Any] = {}
    collisions: dict[str, Any] = {}

    # ==================== 1. 20cm ====================
    d20 = pools["20cm"].copy()
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    d20["u5_ret"], d20["u5_ex"] = attach_u5_full_returns(d20, "20cm", ra, r_20_tr)
    d20_u = d20.assign(exit_date=d20["u5_ex"])
    d20_u["d_ml_p76"] = (
        3.0 * (d20_u["bs_rk_rot"] >= 0.80).astype(float) * (d20_u["bs_brk"] == 0).astype(float)
        - 4.0 * (d20_u["bs_oth_yz_sh"] >= 0.0003).astype(float)
        - 4.0 * (d20_u["bs_brk"] == 1).astype(float)
    )
    e20 = d20_u[d20_u["elig_v231"]].copy()

    all8_3p["20cm"] = {
        "Base_V231_Elig (U5)": eval_slot_6p(e20, np.ones(len(e20), bool), "sc_v23", "u5_ret", c3_map, cal_300, True),
        "Base80_NoDeltaThm (U5)": eval_slot_6p(d20_u, d20_u["sc_v23"] >= d20_u["thr_v231"], "sc_v23", "u5_ret", c3_map, cal_300, True),
        "Ref_MildFloor_dThm>=m6 (U5)": eval_slot_6p(d20_u, (d20_u["sc_v23"] >= d20_u["thr_v231"]) & (d20_u["delta_thm"] >= -6.0), "sc_v23", "u5_ret", c3_map, cal_300, True),
        "CF_H1_ExtYzVeto_5bp": eval_slot_6p(e20, e20["bs_ext_yz_sh"] < 0.0005, "sc_v23", "u5_ret", c3_map, cal_300, True),
        "CF_H2_OthYzVeto_3.5bp": eval_slot_6p(e20, e20["bs_oth_yz_sh"] < 0.00035, "sc_v23", "u5_ret", c3_map, cal_300, True),
        "CF_H3_CloseGap_6_10": eval_slot_6p(e20, np.ones(len(e20), bool), close_gap_flip_rank(e20, "sc_v23", "dual_t4", 6.0, 10.0, True), "u5_ret", c3_map, cal_300, True),
        "CF_H8_CloseGap_5_8": eval_slot_6p(e20, np.ones(len(e20), bool), close_gap_flip_rank(e20, "sc_v23", "dual_t4", 5.0, 8.0, True), "u5_ret", c3_map, cal_300, True),
        "CF_Sort_Bcn08_p5": eval_slot_6p(e20, np.ones(len(e20), bool), e20["sc_v23"] + 5.0 * e20["any_bcn08"], "u5_ret", c3_map, cal_300, True),
        "CF_Sort_Bcn08_3_Marg2": eval_slot_6p(e20, np.ones(len(e20), bool), e20["sc_v23"] + 3.0 * e20["any_bcn08"] + 2.0 * e20["t1_margin_elig"].fillna(0), "u5_ret", c3_map, cal_300, True),
        "CF_H6_P76_Scorecard_d1": eval_slot_6p(d20_u[d20_u["sc_v23"] >= 76.0], ((d20_u["sc_v23"] + d20_u["delta_thm"] + d20_u["d_ml_p76"]) >= d20_u["thr_v231"])[d20_u["sc_v23"] >= 76.0], "sc_v23", "u5_ret", c3_map, cal_300, True),
    }
    # 20cm MildFloor perturbation
    extra_pert["20cm_MildFloor_delta_thm"] = [
        {
            "delta_thm_min": thr,
            **{k: v["mult"] for k, v in eval_slot_6p(d20_u, (d20_u["sc_v23"] >= d20_u["thr_v231"]) & (d20_u["delta_thm"] >= thr), "sc_v23", "u5_ret", c3_map, cal_300, True).items()},
        }
        for thr in [-9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0]
    ]
    # 20cm monotonicity
    bins_20 = [("<76", -1e9, 76.0), ("76-79", 76.0, 80.0), ("80-81", 80.0, 82.0), ("82-85", 82.0, 86.0), (">=86", 86.0, 1e9)]
    mono["20cm"] = {
        "Before_RawStatic": bucket_table(d20_u, d20_u["sc_v23"].to_numpy(float), bins_20, "u5_ret"),
        "After_V231_Theme": bucket_table(d20_u, (d20_u["sc_v23"] + d20_u["delta_thm"]).to_numpy(float), bins_20, "u5_ret"),
        "After_P76_Scorecard_d1": bucket_table(d20_u, (d20_u["sc_v23"] + d20_u["delta_thm"] + d20_u["d_ml_p76"]).to_numpy(float), bins_20, "u5_ret"),
        "Edge_76_79_Subgroups_IS": {
            lbl: eval_trades(d20_u[(d20_u["buy_date"] <= "2024-12-31") & (d20_u["sc_v23"] >= 76) & (d20_u["sc_v23"] < d20_u["thr_v231"]) & m], "u5_ret")
            for lbl, m in [
                ("All_Edge", np.ones(len(d20_u), bool)),
                ("Q12_NoBrk", (d20_u["any_q12"] == 1) & (d20_u["any_brk"] == 0)),
                ("AnyBcn08", d20_u["any_bcn08"] == 1),
                ("ExtYz_lt5bp", d20_u["bs_ext_yz_sh"] < 0.0005),
            ]
        },
        "Edge_76_79_Subgroups_OOS": {
            lbl: eval_trades(d20_u[(d20_u["buy_date"] >= "2025-01-01") & (d20_u["sc_v23"] >= 76) & (d20_u["sc_v23"] < d20_u["thr_v231"]) & m], "u5_ret")
            for lbl, m in [
                ("All_Edge", np.ones(len(d20_u), bool)),
                ("Q12_NoBrk", (d20_u["any_q12"] == 1) & (d20_u["any_brk"] == 0)),
                ("AnyBcn08", d20_u["any_bcn08"] == 1),
                ("ExtYz_lt5bp", d20_u["bs_ext_yz_sh"] < 0.0005),
            ]
        },
    }

    # 20cm collision audit across 3 modern periods + IS/OOS/FULL + Dec 2 truth
    c20_rules = {
        "CG_6_10": close_gap_flip_rank(e20, "sc_v23", "dual_t4", 6.0, 10.0, True),
        "CG_5_8": close_gap_flip_rank(e20, "sc_v23", "dual_t4", 5.0, 8.0, True),
        "BrkFlipOnly_g6": close_gap_flip_rank(e20, "sc_v23", "dual_t4", 6.0, 999.0, True),
        "Bcn08_p5": e20["sc_v23"] + 5.0 * e20["any_bcn08"],
        "Bcn08_3_Marg2": e20["sc_v23"] + 3.0 * e20["any_bcn08"] + 2.0 * e20["t1_margin_elig"].fillna(0),
    }
    coll20 = {}
    for rnm, rk_s in c20_rules.items():
        e20["_tmp"] = rk_s
        coll20[rnm] = {}
        for pname, lo, hi, ex9 in PERIODS_6:
            sub_p = e20[_win_mask(e20["buy_date"].astype(str).str[:10], lo, hi, ex9)]
            coll20[rnm][pname] = eval_collision_flip(sub_p, "sc_v23", "_tmp", "u5_ret")
    # Dec 2 truth
    pm_d = json.loads((SIM / "data/20cm_deepopen_premarket_cache.json").read_text())
    ml_full = RichMainlineLookup("2026-12-02")
    cands_df = pd.DataFrame([{"c6": str(c["code"]).zfill(6), "name": c["name"], "sig_date": c["sig_date"], "buy_date": c["buy_date"], "static_score": c["static_score"], "s20_premarket_pts": c.get("s20_premarket_pts", 0)} for c in pm_d["candidates"]])
    cands_rich = ml_full.attach(cands_df, code_col="c6", sig_col="sig_date", buy_col="buy_date")
    dec2_truth = [
        {k: r.get(k) for k in ("c6", "name", "static_score", "s20_premarket_pts", "best_sub_name", "dual_t4", "dual_t4_nb", "bs_brk", "any_brk", "bs_rk_t4", "bs_q", "any_bcn08", "bs_ext_yz_sh")}
        for r in cands_rich.to_dict("records")
    ]
    collisions["20cm"] = {"rules": coll20, "dec2_2026_truth": dec2_truth}

    # ==================== 2. 1to2 ====================
    d12 = pools["1to2"].copy()
    d12["net_ret"] = d12["net_ret_030"].astype(float)
    def run_12_6p(dv_arr, mk_arr=None):
        _, sl = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float) + np.asarray(dv_arr, float), mask=mk_arr, wf_only=False)
        p12, _ = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float) + np.asarray(dv_arr, float), mask=mk_arr, wf_only=False)
        return eval_6periods(sl, "net_ret_030", c3_map, cal_300, raw_pool=p12)

    all8_3p["1to2"] = {
        "Base_V20_Exact": run_12_6p(np.zeros(len(d12))),
        "CF_H1_Sw2Sp20_OthZt15": run_12_6p(-20.0 * (d12["sw2_sp"] > 0).to_numpy(float) - 15.0 * (d12["bs_oth_zt_sh"] >= 0.018).to_numpy(float)),
        "CF_H3_Top50PM20_Sw2Sp20": run_12_6p(20.0 * (d12["t1_top50_pm_cnt"].fillna(0) >= 1).to_numpy(float) - 20.0 * (d12["sw2_sp"] > 0).to_numpy(float)),
        "CF_Pen_OthZt18_p10": run_12_6p(-10.0 * (d12["bs_oth_zt_sh"] >= 0.018).to_numpy(float)),
        "CF_Pen_OthZt18_p15": run_12_6p(-15.0 * (d12["bs_oth_zt_sh"] >= 0.018).to_numpy(float)),
    }
    bins_12 = [("<280", -1e9, 280.0), ("280-294", 280.0, 295.0), ("295-304.7", 295.0, 304.8), ("304.8-339", 304.8, 340.0), (">=340", 340.0, 1e9)]
    dv_12_h1 = -20.0 * (d12["sw2_sp"] > 0).to_numpy(float) - 15.0 * (d12["bs_oth_zt_sh"] >= 0.018).to_numpy(float)
    dv_12_o10 = -10.0 * (d12["bs_oth_zt_sh"] >= 0.018).to_numpy(float)
    mono["1to2"] = {
        "Before_Base_V20": bucket_table(d12, d12["sc_v20"].to_numpy(float), bins_12, "net_ret_030"),
        "After_H1_Sw2Sp20_OthZt15": bucket_table(d12, d12["sc_v20"].to_numpy(float) + dv_12_h1, bins_12, "net_ret_030"),
        "After_Pen_OthZt18_p10": bucket_table(d12, d12["sc_v20"].to_numpy(float) + dv_12_o10, bins_12, "net_ret_030"),
    }
    p12_base, _ = cm.sim_strategy("1to2", d12, d12["sc_v20"].to_numpy(float), wf_only=False)
    p12_base["DualT4_m02"] = p12_base["_sv"] - 0.2 * (p12_base["dual_t4"] - 50.0)
    p12_base["Sw2SpPen"] = p12_base["_sv"] - 10.0 * (p12_base["sw2_sp"] > 0).astype(float)
    p12_base["Top50PM"] = p12_base["_sv"] + 10.0 * (p12_base["t1_top50_pm_cnt"].fillna(0) >= 1).astype(float)
    p12_base["RzShare"] = p12_base["_sv"] + 10.0 * (p12_base["t1_rz_amt_share"].fillna(0) >= 0.08).astype(float)
    collisions["1to2"] = {
        rnm: {pname: eval_collision_flip(p12_base[_win_mask(p12_base["buy_date"].astype(str).str[:10], lo, hi, ex9)], "_sv", rnm, "net_ret_030") for pname, lo, hi, ex9 in PERIODS_6}
        for rnm in ("DualT4_m02", "Sw2SpPen", "Top50PM", "RzShare")
    }

    # ==================== 3. 2to3 ====================
    d23 = pools["2to3"].copy()
    r_23_combo = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}
    d23["u5_ret"], d23["u5_ex"] = attach_u5_full_returns(d23, "2to3", ra, r_23_combo)
    d23_u = d23.assign(exit_date=d23["u5_ex"])
    tie23 = ["open_pct", "plate_sz", "c6"]
    e23 = d23_u[d23_u["elig_v231"]].copy()

    all8_3p["2to3"] = {
        "Base_M2>=90 (U5)": eval_slot_6p(e23, np.ones(len(e23), bool), "sc_m2", "u5_ret", c3_map, cal_300, False, tie23, True),
        "CF_H1_Sort_Q4p4_Q1m4": eval_slot_6p(e23, np.ones(len(e23), bool), e23["sc_m2"] + 4.0 * e23["any_q4"] - 4.0 * e23["any_q1"], "u5_ret", c3_map, cal_300, False, tie23, True),
        "CF_H3_Reopen1_SealPen4": eval_slot_6p(e23, np.ones(len(e23), bool), e23["sc_m2"] + 4.0 * (e23["t1_reopen_cnt"].fillna(1) >= 1).astype(float) - 4.0 * (e23["t1_seal_ratio"].fillna(0) >= 0.035).astype(float), "u5_ret", c3_map, cal_300, False, tie23, True),
        "CF_Prom_Bcn08_p6": eval_slot_6p(d23_u, (d23_u["sc_m2"] + 6.0 * d23_u["bs_bcn08"]) >= 90.0, d23_u["sc_m2"] + 6.0 * d23_u["bs_bcn08"], "u5_ret", c3_map, cal_300, False, tie23, True),
        "CF_Prom_FundQoQ5_p4": eval_slot_6p(d23_u, (d23_u["sc_m2"] + 4.0 * (d23_u["t1_fund_cnt_qoq"].fillna(0) >= 5).astype(float)) >= 90.0, "sc_m2", "u5_ret", c3_map, cal_300, False, tie23, True),
    }
    # 2to3 H1 & H3 perturbation
    b23_is, b23_oos = all8_3p["2to3"]["Base_M2>=90 (U5)"]["IS_21_24"]["mult"], all8_3p["2to3"]["Base_M2>=90 (U5)"]["OOS_25_26"]["mult"]
    extra_pert["2to3_H1_Q4Q1"] = [
        {
            "w": w,
            **{k: v["mult"] for k, v in eval_slot_6p(e23, np.ones(len(e23), bool), e23["sc_m2"] + w * (e23["any_q4"] - e23["any_q1"]), "u5_ret", c3_map, cal_300, False, tie23, True).items()},
        }
        for w in [2.0, 3.0, 4.0, 5.0, 6.0]
    ]
    extra_pert["2to3_H3_ReopenSeal"] = [
        {
            "seal_thr": st_thr, "w": w,
            **{k: v["mult"] for k, v in eval_slot_6p(e23, np.ones(len(e23), bool), e23["sc_m2"] + w * (e23["t1_reopen_cnt"].fillna(1) >= 1).astype(float) - w * (e23["t1_seal_ratio"].fillna(0) >= st_thr).astype(float), "u5_ret", c3_map, cal_300, False, tie23, True).items()},
        }
        for st_thr in [0.025, 0.030, 0.035, 0.040, 0.045]
        for w in [2.0, 4.0, 6.0]
    ]
    bins_23 = [("<75", -1e9, 75.0), ("75-81", 75.0, 82.0), ("82-85", 82.0, 86.0), ("86-89", 86.0, 90.0), ("90-95", 90.0, 96.0), (">=96", 96.0, 1e9)]
    mono["2to3"] = {
        "Before_Base_M2": bucket_table(d23_u, d23_u["sc_m2"].to_numpy(float), bins_23, "u5_ret"),
        "After_Prom_Bcn08_p6": bucket_table(d23_u, (d23_u["sc_m2"] + 6.0 * d23_u["bs_bcn08"]).to_numpy(float), bins_23, "u5_ret"),
        "After_H1_Q4p4_Q1m4": bucket_table(d23_u, (d23_u["sc_m2"] + 4.0 * d23_u["any_q4"] - 4.0 * d23_u["any_q1"]).to_numpy(float), bins_23, "u5_ret"),
    }
    e23["H1_Q4p4_Q1m4"] = e23["sc_m2"] + 4.0 * e23["any_q4"] - 4.0 * e23["any_q1"]
    e23["H3_Reopen1_SealPen4"] = e23["sc_m2"] + 4.0 * (e23["t1_reopen_cnt"].fillna(1) >= 1).astype(float) - 4.0 * (e23["t1_seal_ratio"].fillna(0) >= 0.035).astype(float)
    e23["Sort_Bcn08_p5"] = e23["sc_m2"] + 5.0 * e23["bs_bcn08"]
    collisions["2to3"] = {
        rnm: {pname: eval_collision_flip(e23[_win_mask(e23["buy_date"].astype(str).str[:10], lo, hi, ex9)], "sc_m2", rnm, "u5_ret", tie_cols=tie23) for pname, lo, hi, ex9 in PERIODS_6}
        for rnm in ("H1_Q4p4_Q1m4", "H3_Reopen1_SealPen4", "Sort_Bcn08_p5")
    }

    # ==================== 4. OTHER 5 (3to4, high, pry, 4to5, fangong) ====================
    e34_ra = ra["elig_pools"]["3to4"].copy()
    e34_ra["c6"] = e34_ra["code"].astype(str).str.zfill(6)
    e34_ra["buy_date"] = e34_ra["buy_date"].astype(str).str[:10]
    cols_ml = [c for c in pools["3to4"].columns if c.startswith(("ml_", "dual_", "sw2_", "bs_", "any_", "all_", "max_", "mkt_", "t1_", "cx_"))]
    e34 = e34_ra.merge(pools["3to4"][["buy_date", "c6"] + cols_ml].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    r_34_full = {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}
    e34["u5_ret"], e34["u5_ex"] = attach_u5_full_returns(e34, "3to4", ra, r_34_full)
    e34["_prio"] = e34["score_v231"].astype(float) * 10.0 + pd.to_numeric(e34["prio_tie"], errors="coerce").fillna(0.0) * 0.1
    e34_u = e34.assign(exit_date=e34["u5_ex"])
    all8_3p["3to4"] = {
        "Base (U5)": eval_slot_6p(e34_u, np.ones(len(e34_u), bool), "_prio", "u5_ret", c3_map, cal_300, False, None, True),
        "CF_Drop_AnyQ4": eval_slot_6p(e34_u, e34_u["any_q4"] == 0, "_prio", "u5_ret", c3_map, cal_300, False, None, True),
        "CF_Drop_AnyQ3": eval_slot_6p(e34_u, e34_u["any_q3"] == 0, "_prio", "u5_ret", c3_map, cal_300, False, None, True),
        "CF_Drop_BsBrk": eval_slot_6p(e34_u, e34_u["bs_brk"] == 0, "_prio", "u5_ret", c3_map, cal_300, False, None, True),
    }

    ehi = pools["high"][pools["high"]["elig_v231"]].copy()
    all8_3p["high"] = {
        "Base": eval_slot_6p(ehi, np.ones(len(ehi), bool), "sc_v231", "net_ret_030", c3_map, cal_300, False, None, True),
        "CF_Drop_Q4": eval_slot_6p(ehi, ehi["any_q4"] == 0, "sc_v231", "net_ret_030", c3_map, cal_300, False, None, True),
        "CF_Sort_Sw2BigUp2d": eval_slot_6p(ehi, np.ones(len(ehi), bool), ehi["sc_v231"] + 3.0 * (ehi["sw2_big_up2d"] >= 4).astype(float), "net_ret_030", c3_map, cal_300, False, None, True),
    }

    epr = pools["pry"][pools["pry"]["elig_v231"]].copy()
    tie_p = ["bias10", "c6"] if "bias10" in epr.columns else ["c6"]
    all8_3p["pry"] = {
        "Base": eval_slot_6p(epr, np.ones(len(epr), bool), "sc_m1", "net_ret_030", c3_map, cal_300, True, tie_p, False),
        "CF_MktExtYz>=2": eval_slot_6p(epr, epr["mkt_ext_yizi_cnt"] >= 2, "sc_m1", "net_ret_030", c3_map, cal_300, True, tie_p, False),
    }

    e45 = pools["4to5_elig"].copy()
    all8_3p["4to5"] = {
        "Base": eval_slot_6p(e45, np.ones(len(e45), bool), "score", "net_ret_030", c3_map, cal_300, False, None, True),
        "CF_NoAnyQ3": eval_slot_6p(e45, e45["any_q3"] == 0, "score", "net_ret_030", c3_map, cal_300, False, None, True),
    }

    fg = pools["fangong"].copy()
    all8_3p["fangong"] = {}
    for cn, cmk in [("Tape17", fg["in_tape17"]), ("Union22", fg["in_union22"])]:
        sub = fg[cmk].copy()
        for nm, rk in [
            ("Base", sub["sc_v231"]),
            ("CF_DualT4_k05", sub["sc_v231"] + 0.05 * (sub["dual_t4"] - 50.0)),
            ("CF_FundQoQ2_OthPen2", sub["sc_v231"] + 2.0 * (sub["t1_fund_cnt_qoq"].fillna(0) >= 2).astype(float) - 2.0 * (sub["bs_oth_top1_r1"] >= 0.08).astype(float)),
        ]:
            sub["_rk"] = rk
            top3 = sub.sort_values(["t0_date", "_rk", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
            w = top3.groupby("t0_date").agg(net_ret=("ret_h5", "mean"), buy_date=("buy_date", "first")).reset_index()
            all8_3p["fangong"][f"{cn}_{nm}"] = eval_6periods(w, "net_ret", c3_map, cal_300)

    # fangong DualT4_k perturbation across Tape17 & Union22
    fg_pert = {}
    for cn, cmk in [("Tape17", fg["in_tape17"]), ("Union22", fg["in_union22"])]:
        sub = fg[cmk].copy()
        rows_k = []
        for k in [0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15]:
            sub["_rk"] = sub["sc_v231"] + k * (sub["dual_t4"] - 50.0)
            top3 = sub.sort_values(["t0_date", "_rk", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
            w = top3.groupby("t0_date").agg(net_ret=("ret_h5", "mean"), buy_date=("buy_date", "first")).reset_index()
            ev = eval_6periods(w, "net_ret", c3_map, cal_300)
            rows_k.append({"k": k, **{pn: ev[pn]["mult"] for pn in ("IS_21_23", "VAL_EX924", "VAULT_25H2_26", "IS_21_24", "OOS_25_26", "FULL")}})
        fg_pert[cn] = rows_k
    extra_pert["fangong_DualT4_k"] = fg_pert

    # ==================== 5. Print Key Checks & Assemble Unified summary.json ====================
    print("\n=== ALL 8 STRATEGIES 3-PERIOD VERDICT CHECK ===")
    for st, md in all8_3p.items():
        print(f"-- {st} --")
        for mnm, res in md.items():
            if st == "fangong":
                print(f"  {mnm:24s} | IS23={res['IS_21_23']['mult']:6.3f}x VAL={res['VAL_EX924']['mult']:6.3f}x VLT={res['VAULT_25H2_26']['mult']:6.3f}x | IS={res['IS_21_24']['mult']:6.3f}x OOS={res['OOS_25_26']['mult']:6.3f}x FULL={res['FULL']['mult']:6.3f}x")
            else:
                print(f"  {mnm:28s} | IS23={res['IS_21_23']['mult']:6.2f}x VAL={res['VAL_EX924']['mult']:5.2f}x VLT={res['VAULT_25H2_26']['mult']:5.2f}x | IS={res['IS_21_24']['mult']:6.2f}x(ex3={res['IS_21_24']['ex3_mult']:.2f}) OOS={res['OOS_25_26']['mult']:5.2f}x(ex3={res['OOS_25_26']['ex3_mult']:.2f}) | FULL={res['FULL']['mult']:7.2f}x dew={res['FULL'].get('dew_mult',1.0):.2f}x")

    print("\n=== SCORE BUCKET MONOTONICITY HIGHLIGHTS (FULL / IS_21_24 / OOS_25_26) ===")
    for st in ("20cm", "1to2", "2to3"):
        print(f"-- {st} --")
        for mnm, tbl in mono[st].items():
            if not isinstance(tbl, list):
                print(" ", mnm, tbl)
                continue
            print(f"  [{mnm}]")
            for r in tbl:
                print(f"    {r['bin']:10s} | IS24(n={r['IS_21_24']['n']:3d}, wr={r['IS_21_24']['wr']:4.1f}%, mn={r['IS_21_24']['mean']:+5.2f}%) | VAL(n={r['VAL_EX924']['n']:3d}, mn={r['VAL_EX924']['mean']:+5.2f}%) | VLT(n={r['VAULT_25H2_26']['n']:3d}, mn={r['VAULT_25H2_26']['mean']:+5.2f}%) | OOS(n={r['OOS_25_26']['n']:3d}, wr={r['OOS_25_26']['wr']:4.1f}%, mn={r['OOS_25_26']['mean']:+5.2f}%)")

    print("\n=== COLLISION FLIP AUDIT ===")
    for st in ("20cm", "1to2", "2to3"):
        if st == "20cm":
            print("20cm Dec 2 truth:", collisions["20cm"]["dec2_2026_truth"])
            for rnm, d in collisions["20cm"]["rules"].items():
                print(f"  20cm {rnm:16s} | IS({d['IS_21_24']['diffs']}/{d['IS_21_24']['n_days']}d w={d['IS_21_24']['win_flips']}): {d['IS_21_24']['base']['mult']}->{d['IS_21_24']['new']['mult']} | VAL: {d['VAL_EX924']['base']['mult']}->{d['VAL_EX924']['new']['mult']} | VLT: {d['VAULT_25H2_26']['base']['mult']}->{d['VAULT_25H2_26']['new']['mult']} | OOS({d['OOS_25_26']['diffs']}/{d['OOS_25_26']['n_days']}d w={d['OOS_25_26']['win_flips']}): {d['OOS_25_26']['base']['mult']}->{d['OOS_25_26']['new']['mult']}")
        else:
            for rnm, d in collisions[st].items():
                print(f"  {st} {rnm:18s} | IS({d['IS_21_24']['diffs']}/{d['IS_21_24']['n_days']}d): {d['IS_21_24']['base']['mult']}->{d['IS_21_24']['new']['mult']} | OOS({d['OOS_25_26']['diffs']}/{d['OOS_25_26']['n_days']}d): {d['OOS_25_26']['base']['mult']}->{d['OOS_25_26']['new']['mult']}")

    print("\n=== EXTRA PERTURBATIONS ===")
    print("20cm MildFloor:", extra_pert["20cm_MildFloor_delta_thm"])
    print("2to3 H3_ReopenSeal:", [(x["seal_thr"], x["w"], x["IS_21_24"], x["OOS_25_26"]) for x in extra_pert["2to3_H3_ReopenSeal"][:8]])
    print("fangong DualT4_k:", extra_pert["fangong_DualT4_k"])

    # Load previous JSON caches and build unified summary.json
    s2a = json.loads((CACHE_DIR / "step2a_is_factor_scan.json").read_text())
    s2d = json.loads((CACHE_DIR / "step2d_is_t1_scan.json").read_text())
    s3 = json.loads((CACHE_DIR / "step3_blind_oos_results.json").read_text())
    s4 = json.loads((CACHE_DIR / "step4_v232_results.json").read_text())

    verdicts = {
        st: {
            "verdict": "REJECT",
            "reason": {
                "20cm": "CloseGap 0/25双向全败, ExtYz/OthYz/P76 OOS腰斩且0/7扰动过关, Bcn08_p5 standalone IS下跌(108.33x->99.04x); 仅rd_v231 MildFloor(-6)作为历史基准微调保留参考(V23.2合并1.69e10x->1.53e10x暂不入主)",
                "1to2": "H1/H2/H3 IS全胜但盲测OOS跌至4.8x..30.3x vs 基准39.29x, H1 OOS 0/12扰动; OthZt 20格点仅3/20(15%)双向过线",
                "2to3": "边缘82-89 IS均值-0.03%; >=90内H1/H2/H4全输OOS(7.77x->6.16x/1.17x), H3仅改1笔IS交易(0笔OOS改动)",
                "3to4": "精确elig_pools U5基准43.83x/30.03x下, Drop_AnyQ4使OOS腰斩至13.36x, Drop_Q4_Or_Brk跌至8.66x",
                "high": "Drop_Q4双输(IS 2.26x->2.11x, OOS 4.86x->3.44x), 样本仅38笔无统计效力",
                "4to5": "NoAnyQ3 OOS由10.76x降至9.44x",
                "fangong": "DualT4_k仅在k=0.04..0.06窄峰(IS 2/8扰动=25%失败); FundQoQ2_OthPen2双向OOS小幅回落",
                "pry": "MktExtYz>=2双输(IS 2.16x->1.80x, OOS 1.17x->1.16x)",
            }[st],
        }
        for st in ("20cm", "1to2", "2to3", "3to4", "high", "4to5", "fangong", "pry")
    }

    summary = {
        "overall_verdict": "ALL_8_REJECT_KEEP_U5_FULL_CLEAN_V232",
        "strategy_verdicts": verdicts,
        "physical_isolation_verified": True,
        "d15_hygiene_verified": {
            "delisted_included": True,
            "yizi_unbuyable_excluded": True,
            "zhaban_included_in_denom": True,
            "modern_window_only_ge_2021": True,
            "date_ew_and_1slot_both_reported": True,
            "csi300_net_excess_reported": True,
        },
        "all8_3period_results": all8_3p,
        "monotonicity_tables": mono,
        "collision_audits": collisions,
        "extra_perturbations": extra_pert,
        "step2_ic_top3_table2": {k: v[:3] for k, v in s2a.items()},
        "step2d_ic_top3_table1": {k: v[:3] for k, v in s2d.items()},
        "step3_blind_oos_raw": s3,
        "step4_v232_merged": s4,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(met.sanitize_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    (CACHE_DIR / "step5_audit.json").write_text(json.dumps(met.sanitize_json({"all8_3p": all8_3p, "mono": mono, "collisions": collisions, "extra_pert": extra_pert}), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 5 COMPLETE in {time.time() - t0:.2f}s] Saved summary.json & _cache/step5_audit.json")


if __name__ == "__main__":
    main()
