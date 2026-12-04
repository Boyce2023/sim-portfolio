#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_blind_eval_perturbation_trunc.py
======================================
Runs the IS-LOCKED 6-Pillar specification blindly across:
  - IS (2021-01-01..2024-12-31)
  - VAL (2025-01-01..2025-12-31)
  - VAULT (2026-01-01..2026-12-02)
  - 2026Q4 (2026-10-01..2026-12-02)
  - FULL (2021-01-01..2026-12-02)
  - Year-by-year 2021..2026
Plus:
  - Physical 2024-12-31 truncation drift == 0.0 proof
  - Parameter perturbation grids (+/-20% & adjacent thresholds)
  - Top-5 best & worst trades verified against raw a_daily + raw LHB
  - Fine-grain quarterly & 2025-2026 monthly complementarity vs 独立五板 (Full 10cm & SZ-avoid-letter)
  - Read-only V25 8-strategy main account empty-slot vs 10%/20% parallel satellite check
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import engine_eval as ev  # noqa: E402
from step2_exit_tree_and_switch_is import build_is_score_features, make_equity_switch  # noqa: E402

WINDOWS = [
    ("IS", "2021-01-01", "2024-12-31"),
    ("VAL", "2025-01-01", "2025-12-31"),
    ("VAULT", "2026-01-01", "2026-12-02"),
    ("2026Q4", "2026-10-01", "2026-12-02"),
    ("FULL", "2021-01-01", "2026-12-02"),
]


def prepare_df_with_regime(df_raw: pd.DataFrame, mkt_df: pd.DataFrame) -> pd.DataFrame:
    df = build_is_score_features(df_raw)
    m = mkt_df.copy()
    ew20_nav = (1.0 + m["mkt_20cm_ew_ret"].fillna(0.0)).cumprod()
    for win in (20, 45, 48, 50, 60, 70, 72, 75, 80):
        m[f"ew20cm_gt_ma{win}"] = ew20_nav > ew20_nav.rolling(win, min_periods=max(10, win // 2)).mean()
    mcols = [
        "date", "sz399107_dist_ma20", "sz399107_dist_ma60", "hs300_dist_ma20", "hs300_dist_ma60",
        "ew20cm_dist_ma20", "ew20cm_dist_ma60", "mkt_20cm_zt_1d_ret_ma5", "t2_q1_cnt",
    ] + [f"ew20cm_gt_ma{w}" for w in (20, 45, 48, 50, 60, 70, 72, 75, 80)]
    df = df.merge(m[mcols], left_on="sig_date", right_on="date", how="left", suffixes=("", "_mkt"))
    if "date_mkt" in df.columns:
        df.drop(columns=["date_mkt"], inplace=True)
    return df


def compact_res(res: dict[str, Any]) -> dict[str, Any]:
    s1 = {k: v for k, v in res["s1"].items() if k not in ("dr_w", "trades")}
    ew = {k: v for k, v in res["ew"].items() if k not in ("dr_ew4_w",)}
    return {
        "n_pool": res["n_pool"],
        "csi300_mult": res["csi300_mult"],
        "csi300_ret_pct": res["csi300_ret_pct"],
        "s1": s1,
        "ew": ew,
    }


def eval_stage(
    sub_df: pd.DataFrame,
    fwd_paths: dict[tuple[str, str], Any],
    cal: list[str],
    c300: np.ndarray,
    exit_cfg: dict[str, Any],
    rank_col: str,
    switch_fn=None,
    cooldown: int = 4,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fee_lbl, fee_rt in [("030", 0.003), ("080", 0.008)]:
        tdf = ev.simulate_df(sub_df, fwd_paths, exit_cfg, fee_rt=fee_rt)
        wins = {}
        for wnm, lo, hi in WINDOWS:
            r = ev.eval_s1_and_ew(tdf, cal, c300, lo, hi, rank_col=rank_col, switch_fn=switch_fn, same_stock_cooldown=cooldown)
            wins[wnm] = compact_res(r)
        yrs = {}
        for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
            hi_y = "2026-12-02" if yr == "2026" else f"{yr}-12-31"
            ry = ev.eval_s1_and_ew(tdf, cal, c300, f"{yr}-01-01", hi_y, rank_col=rank_col, switch_fn=switch_fn, same_stock_cooldown=cooldown)
            yrs[yr] = compact_res(ry)
        out[fee_lbl] = {"windows": wins, "years": yrs}
        if fee_lbl == "030":
            # Save FULL daily series and trades for refined stages
            r_full = ev.eval_s1_and_ew(tdf, cal, c300, "2021-01-01", "2026-12-02", rank_col=rank_col, switch_fn=switch_fn, same_stock_cooldown=cooldown)
            out["_full_s1_dr"] = r_full["s1"]["dr_w"]
            out["_full_ew4_dr"] = r_full["ew"]["dr_ew4_w"]
            out["_full_s1_trades"] = r_full["s1"]["trades"]
            out["_all_trades"] = tdf
    return out


def eval_five_board_curves(fb_df: pd.DataFrame, cal: list[str], c300: np.ndarray, mode: str) -> dict[str, Any]:
    """
    Evaluate 独立五板 curves across 2021-2026:
      mode == "SZ_avoid_sw" : SZ10, reg_any_flag == 0, with causal Core-1 switch
      mode == "SZ_avoid"    : SZ10, reg_any_flag == 0, no switch
      mode == "All10_avoid" : SH10+SZ10, reg_any_flag == 0, no switch
      mode == "All10_raw"   : SH10+SZ10, all (incl reg), no switch
    """
    d2i = {d: i for i, d in enumerate(cal)}
    sub = fb_df.copy()
    if mode.startswith("SZ"):
        sub = sub[sub["mkt"] == "SZ"].copy()
    if "avoid" in mode:
        sub = sub[sub["reg_any_flag"] == 0].copy()

    # For Core-1 causal switch, check recent 3 settled ALL-SZ (before avoid) or settled trades
    if mode == "SZ_avoid_sw":
        # Exact Core 1 switch on SZ: look at last 3 settled SZ trades (incl reg flags!)
        all_sz = fb_df[fb_df["mkt"] == "SZ"].sort_values(["buy_date", "amt_yi", "c6"], ascending=[True, False, True]).copy()
        hist = []  # (exit_date, net030, reg_flag)
        off_dates = set()
        for r in all_sz.itertuples(index=False):
            bdt = str(r.buy_date)
            settled = [x for x in hist if x[0] < bdt]
            l3 = settled[-3:]
            is_off = False
            if len(l3) >= 2:
                reg_cnt = sum(x[2] for x in l3)
                l2 = l3[-2:]
                loss2 = all(x[1] < 0 for x in l2)
                loss3 = (len(l3) == 3 and sum(1 for x in l3 if x[1] > 0) <= 1 and float(np.mean([x[1] for x in l3])) < 0)
                if reg_cnt >= 2 or loss2 or loss3:
                    is_off = True
            if is_off:
                off_dates.add(bdt)
            hist.append((str(r.exit_date), float(r.net_ret_030), int(r.reg_any_flag)))
        sub = sub[~sub["buy_date"].isin(off_dates)].copy()

    sub = sub.sort_values(["buy_date", "amt_yi", "c6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
    # Single-slot S1 MTM curve (matching dual_core_temp_radar / native monster: bdt > free_ex)
    dr_s1 = np.zeros(len(cal), dtype=np.float64)
    free_ex = ""
    kept = []
    for bdt, grp in sub.groupby("buy_date", sort=True):
        if free_ex and bdt <= free_ex:
            continue
        row = grp.iloc[0]
        kept.append(row)
        free_ex = str(row["exit_date"])
        segs = json.loads(row["segs_json"])
        for k_idx, (dt_s, m) in enumerate(segs):
            ti = d2i.get(dt_s)
            if ti is not None:
                mult = float(m)
                if k_idx == 0:
                    mult *= (1.0 - 0.0015)
                if k_idx == len(segs) - 1:
                    mult *= (1.0 - 0.003) / (1.0 - 0.0015)
                dr_s1[ti] = (1.0 + dr_s1[ti]) * mult - 1.0
    return {"dr": dr_s1, "trades": pd.DataFrame(kept)}


def curve_stats(dr: np.ndarray, cal: list[str], c300: np.ndarray, lo: str, hi: str) -> dict[str, Any]:
    cal_a = np.array(cal, dtype="<U10")
    m = (cal_a >= lo) & (cal_a <= hi)
    tw = int(m.sum())
    if tw == 0:
        return {"mult": 1.0, "mdd": 0.0, "sharpe": 0.0, "xs300_pp": 0.0}
    ds = dr[m]
    c3 = float(np.prod(1.0 + c300[m]))
    nav = float(np.prod(1.0 + ds))
    mdd, _ = ev.calc_mdd(ds)
    sd = float(np.std(ds, ddof=1)) if tw > 1 else 0.0
    sh = float(np.mean(ds) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
    return {
        "mult": round(nav, 4),
        "ret_pct": round((nav - 1.0) * 100.0, 2),
        "mdd": round(mdd, 1),
        "sharpe": round(sh, 2),
        "csi300_pct": round((c3 - 1.0) * 100.0, 2),
        "xs300_pp": round((nav - c3) * 100.0, 2),
    }


def main() -> None:
    t0 = time.time()
    df_raw = pd.read_parquet(CACHE_DIR / "master_full.parquet")
    fwd_paths = pickle.load(open(CACHE_DIR / "fwd_paths_full.pkl", "rb"))
    mkt_df = pd.read_parquet(CACHE_DIR / "market_daily_pit.parquet")
    fb_df = pd.read_parquet(CACHE_DIR / "five_board_trades_full.parquet")
    cal = sorted(mkt_df["date"].unique().tolist())
    c300 = ev.load_csi300_daily(cal)

    df = prepare_df_with_regime(df_raw, mkt_df)

    # =========================================================================
    # 1. SEQUENTIAL 6-PILLAR ABLATION ACROSS IS / VAL / VAULT / 2026Q4
    # =========================================================================
    print("\n================ [PART 1] 6-PILLAR ABLATION (LOCKED ON IS, BLIND VAL & VAULT) ================")
    e_d4 = {"base_h": 4}
    e_p5 = {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}

    m_p1 = df["p1_has_1d"] & df["p1_mkt1t_ge05"]
    m_p2 = m_p1 & df["p2_amt_ge5"]
    m_p3 = m_p2 & df["p3_sub_unbroken"] & (df["sc_6pt"] >= 3)
    m_p6 = m_p3 & df["ew20cm_gt_ma60"].fillna(False)

    stages = [
        ("L0_RawBase_05", df, e_d4, "lhb_inst_net_yi", None, 0),
        ("L0b_RawProto_08", df[df["lhb_inst_net_yi"] >= 0.8].copy(), e_d4, "lhb_inst_net_yi", None, 4),
        ("L1_+Pillar1(1d+MktNorm)", df[m_p1].copy(), e_d4, "inst_1d_mkt1t_norm", None, 4),
        ("L2_+Pillar2(Amt>=5)", df[m_p2].copy(), e_d4, "inst_1d_mkt1t_norm", None, 4),
        ("L3_+Pillar3(AtomT2_sc>=3)", df[m_p3].copy(), e_d4, "inst_1d_mkt1t_norm", None, 4),
        ("L4_+Pillar4(RankScore)", df[m_p3].copy(), e_d4, "rank_score", None, 4),
        ("L5_+Pillar5(ExitTree)", df[m_p3].copy(), e_p5, "rank_score", None, 4),
        ("L6_+Pillar6(EW20>MA60)", df[m_p6].copy(), e_p5, "rank_score", None, 4),
        ("L6b_+Pillar6(SymDualEQ)", df[m_p3].copy(), e_p5, "rank_score", make_equity_switch("sym_dual", {"loss2": -3.0, "rec1": 3.0, "rec2": 1.0}), 4),
        ("L6c_Combo(EW20>MA60+SymDual)", df[m_p6].copy(), e_p5, "rank_score", make_equity_switch("sym_dual", {"loss2": -3.0, "rec1": 3.0, "rec2": 1.0}), 4),
    ]

    ablation_res: dict[str, Any] = {}
    stage_objs: dict[str, Any] = {}
    for snm, sdf, ecfg, rcol, swf, cd in stages:
        res = eval_stage(sdf, fwd_paths, cal, c300, ecfg, rcol, switch_fn=swf, cooldown=cd)
        stage_objs[snm] = res
        ablation_res[snm] = {"030": res["030"], "080": res["080"]}
        w = res["030"]["windows"]
        w80 = res["080"]["windows"]
        print(
            f"  {snm:28s} | "
            f"IS({w['IS']['s1']['n']:2d}): {w['IS']['s1']['mult']:5.2f}x(mdd={w['IS']['s1']['mdd']:4.1f}%,ew4={w['IS']['ew']['slot4_mult']:4.2f}x) | "
            f"VAL({w['VAL']['s1']['n']:2d}): {w['VAL']['s1']['mult']:5.2f}x(mdd={w['VAL']['s1']['mdd']:4.1f}%,ew4={w['VAL']['ew']['slot4_mult']:4.2f}x) | "
            f"VAULT({w['VAULT']['s1']['n']:2d}): {w['VAULT']['s1']['mult']:5.2f}x(mdd={w['VAULT']['s1']['mdd']:4.1f}%,ew4={w['VAULT']['ew']['slot4_mult']:4.2f}x) | "
            f"Q4({w['2026Q4']['s1']['n']:2d}): {w['2026Q4']['s1']['mult']:4.2f}x | "
            f"FULL 30/80: {w['FULL']['s1']['mult']:6.2f}x / {w80['FULL']['s1']['mult']:6.2f}x (ex3={w['FULL']['s1']['ex3_mult']:5.2f}x)"
        )

    print("\n=== [YEAR-BY-YEAR COMPARISON: RawProto_08 vs L5 (Unswitched) vs L6 (EW20>MA60) vs CSI300] ===")
    yr_table = {}
    for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
        r0 = ablation_res["L0b_RawProto_08"]["030"]["years"][yr]
        r5 = ablation_res["L5_+Pillar5(ExitTree)"]["030"]["years"][yr]
        r6 = ablation_res["L6_+Pillar6(EW20>MA60)"]["030"]["years"][yr]
        r6b = ablation_res["L6b_+Pillar6(SymDualEQ)"]["030"]["years"][yr]
        yr_table[yr] = {"Raw08": r0, "L5": r5, "L6": r6, "L6b": r6b}
        print(
            f"  {yr} | CSI300={r0['csi300_ret_pct']:+6.2f}% | "
            f"Raw08: S1(n={r0['s1']['n']:2d}) {r0['s1']['mult']:5.3f}x EW4={r0['ew']['slot4_mult']:5.3f}x | "
            f"L5(NoSW): S1(n={r5['s1']['n']:2d}) {r5['s1']['mult']:5.3f}x EW4={r5['ew']['slot4_mult']:5.3f}x | "
            f"L6(MA60): S1(n={r6['s1']['n']:2d}) {r6['s1']['mult']:5.3f}x(mdd={r6['s1']['mdd']:4.1f}%) EW4={r6['ew']['slot4_mult']:5.3f}x | "
            f"L6b(Sym): S1(n={r6b['s1']['n']:2d}) {r6b['s1']['mult']:5.3f}x"
        )

    # =========================================================================
    # 2. PHYSICAL 2024-12-31 TRUNCATION ZERO-DRIFT PROOF
    # =========================================================================
    print("\n================ [PART 2] PHYSICAL 2024-12-31 TRUNCATION ZERO-DRIFT ================")
    df_tr_raw = pd.read_parquet(CACHE_DIR / "master_trunc2024.parquet")
    fwd_tr = pickle.load(open(CACHE_DIR / "fwd_paths_trunc2024.pkl", "rb"))
    mkt_tr = mkt_df[mkt_df["date"] <= "2024-12-31"].copy()
    cal_tr = sorted(mkt_tr["date"].unique().tolist())
    c300_tr = ev.load_csi300_daily(cal_tr)
    df_tr = prepare_df_with_regime(df_tr_raw, mkt_tr)

    safe_dt = "2024-12-16"
    safe_idx = cal_tr.index(safe_dt)
    m_tr_p6 = df_tr["p1_has_1d"] & df_tr["p1_mkt1t_ge05"] & df_tr["p2_amt_ge5"] & df_tr["p3_sub_unbroken"] & (df_tr["sc_6pt"] >= 3) & df_tr["ew20cm_gt_ma60"].fillna(False)
    t_tr = ev.simulate_df(df_tr[m_tr_p6].copy(), fwd_tr, e_p5, fee_rt=0.003)
    t_tr = t_tr[t_tr["exit_date"] <= safe_dt].copy()
    r_tr = ev.eval_s1_and_ew(t_tr, cal_tr, c300_tr, "2021-01-01", safe_dt, rank_col="rank_score", same_stock_cooldown=4)

    t_fl_all = stage_objs["L6_+Pillar6(EW20>MA60)"]["_all_trades"]
    t_fl_safe = t_fl_all[t_fl_all["exit_date"] <= safe_dt].copy()
    r_fl = ev.eval_s1_and_ew(t_fl_safe, cal, c300, "2021-01-01", safe_dt, rank_col="rank_score", same_stock_cooldown=4)

    dr_diff = float(np.max(np.abs(r_fl["s1"]["dr_w"] - r_tr["s1"]["dr_w"])))
    tr_f = r_fl["s1"]["trades"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
    tr_t = r_tr["s1"]["trades"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
    assert len(tr_f) == len(tr_t)
    ret_diff = float(np.max(np.abs(tr_f["net_ret"].to_numpy() - tr_t["net_ret"].to_numpy())))
    assert dr_diff == 0.0 and ret_diff == 0.0
    print(f"  [TRUNC PASS] L6 <= {safe_dt}: S1 n_trades={len(tr_t)}, max_dr_diff={dr_diff:.1f}, max_trade_ret_diff={ret_diff:.1f}")

    # =========================================================================
    # 3. PARAMETER PERTURBATION GRID (+/-20% & ADJACENT THRESHOLDS)
    # =========================================================================
    print("\n================ [PART 3] PARAMETER PERTURBATION GRID (L6 & L5) ================")
    pert_rows = []
    def _run_p(dim: str, val_lbl: str, m_mask: pd.Series, exit_c: dict[str, Any]):
        sub = df[m_mask].copy()
        tdf = ev.simulate_df(sub, fwd_paths, exit_c, fee_rt=0.003)
        r_is = ev.eval_s1_and_ew(tdf, cal, c300, "2021-01-01", "2024-12-31", rank_col="rank_score", same_stock_cooldown=4)
        r_val = ev.eval_s1_and_ew(tdf, cal, c300, "2025-01-01", "2025-12-31", rank_col="rank_score", same_stock_cooldown=4)
        r_vlt = ev.eval_s1_and_ew(tdf, cal, c300, "2026-01-01", "2026-12-02", rank_col="rank_score", same_stock_cooldown=4)
        r_full = ev.eval_s1_and_ew(tdf, cal, c300, "2021-01-01", "2026-12-02", rank_col="rank_score", same_stock_cooldown=4)
        pass_all = (
            r_is["s1"]["excess_csi300_pp"] > 0
            and r_val["s1"]["excess_csi300_pp"] > 0
            and r_vlt["s1"]["excess_csi300_pp"] > 0
            and r_full["s1"]["mult"] > 5.0
        )
        pert_rows.append({
            "dim": dim, "val": val_lbl,
            "is_n": r_is["s1"]["n"], "is_mult": r_is["s1"]["mult"], "is_xs": r_is["s1"]["excess_csi300_pp"],
            "val_n": r_val["s1"]["n"], "val_mult": r_val["s1"]["mult"], "val_xs": r_val["s1"]["excess_csi300_pp"],
            "vault_n": r_vlt["s1"]["n"], "vault_mult": r_vlt["s1"]["mult"], "vault_xs": r_vlt["s1"]["excess_csi300_pp"],
            "full_mult": r_full["s1"]["mult"], "full_mdd": r_full["s1"]["mdd"], "full_ex3": r_full["s1"]["ex3_mult"],
            "ew4_full": r_full["ew"]["slot4_mult"],
            "pass": pass_all,
        })
        print(f"  {dim:16s} = {val_lbl:10s} | IS={r_is['s1']['mult']:5.2f}x | VAL={r_val['s1']['mult']:5.2f}x | VAULT={r_vlt['s1']['mult']:5.2f}x | FULL={r_full['s1']['mult']:6.2f}x(ex3={r_full['s1']['ex3_mult']:5.2f}x,mdd={r_full['s1']['mdd']:4.1f}%) | {'PASS' if pass_all else 'FAIL'}")

    base_fix = df["p1_has_1d"] & df["p3_sub_unbroken"]
    for th in (0.40, 0.45, 0.50, 0.55, 0.60):
        _run_p("mkt1t_norm", f">={th:.2f}", base_fix & (df["inst_1d_mkt1t_norm"].fillna(0) >= th) & df["p2_amt_ge5"] & (df["sc_6pt"] >= 3) & df["ew20cm_gt_ma60"].fillna(False), e_p5)
    for a_th in (3.5, 4.0, 5.0, 6.0, 7.0):
        _run_p("amt_yi", f">={a_th:.1f}yi", base_fix & df["p1_mkt1t_ge05"] & (df["amt_yi"] >= a_th) & (df["sc_6pt"] >= 3) & df["ew20cm_gt_ma60"].fillna(False), e_p5)
    for sc_th in (2, 3, 4):
        _run_p("sc_6pt", f">={sc_th}", base_fix & df["p1_mkt1t_ge05"] & df["p2_amt_ge5"] & (df["sc_6pt"] >= sc_th) & df["ew20cm_gt_ma60"].fillna(False), e_p5)
    for d1_th in (-0.03, -0.035, -0.04, -0.045, -0.05):
        _run_p("d1_cut_thr", f"{d1_th*100:.1f}%", m_p6, {**e_p5, "d1_cut_thr": d1_th})
    for bh in (3, 4, 5):
        _run_p("base_h", f"D{bh}", m_p6, {**e_p5, "base_h": bh})
    for ma_w in (45, 48, 50, 60, 70, 72, 75, 80):
        _run_p("ew20_ma_win", f"MA{ma_w}", m_p3 & df[f"ew20cm_gt_ma{ma_w}"].fillna(False), e_p5)
    for op_lbl, op_m in [("NoCap", pd.Series(True, index=df.index)), ("op>=-3%", df["t1_open_ret"]>=-0.03), ("op>=-2%", df["t1_open_ret"]>=-0.02), ("op<=+10%", df["t1_open_ret"]<=0.10), ("op<=+8%", df["t1_open_ret"]<=0.08)]:
        _run_p("open_filter", op_lbl, m_p6 & op_m, e_p5)

    n_pass = sum(1 for r in pert_rows if r["pass"])
    print(f"  [PERTURBATION SUMMARY] {n_pass}/{len(pert_rows)} ({n_pass/len(pert_rows)*100:.1f}%) PASS all 3 periods beating CSI300 & FULL>5x!")

    # =========================================================================
    # 4. TOP-5 BEST & WORST TRADES RAW OHLC + RAW LHB VERIFICATION
    # =========================================================================
    print("\n================ [PART 4] TOP-5 BEST & WORST TRADES RAW CHECK (L6) ================")
    t_l6 = stage_objs["L6_+Pillar6(EW20>MA60)"]["_full_s1_trades"].copy()
    assert (t_l6["exit_date"] > t_l6["buy_date"]).all(), "T+0 violation found!"
    t_l6_s = t_l6.sort_values("net_ret", ascending=False)
    extremes = pd.concat([t_l6_s.head(5), t_l6_s.tail(5)])

    raw_daily = pd.concat([
        pd.read_parquet(SIM / "data/cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"]),
        pd.read_parquet(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet", columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"]),
    ], ignore_index=True)
    raw_daily["c6"] = raw_daily["ticker"].astype(str).str[:6]
    raw_daily["dt"] = pd.to_datetime(raw_daily["date"]).dt.strftime("%Y-%m-%d")
    lb = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"])
    ls = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"])
    lhb_raw = pd.concat([lb, ls], ignore_index=True)
    lhb_raw["dt"] = lhb_raw["TRADE_DATE"].astype(str).str[:10]
    lhb_raw["c6"] = lhb_raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)

    extreme_records = []
    for idx_ex, r in enumerate(extremes.itertuples(index=False)):
        tag = f"BEST#{idx_ex+1}" if idx_ex < 5 else f"WORST#{idx_ex-4}"
        rd_b = raw_daily[(raw_daily["c6"] == r.code6) & (raw_daily["dt"] == r.buy_date)].iloc[0]
        rd_x = raw_daily[(raw_daily["c6"] == r.code6) & (raw_daily["dt"] == r.exit_date)].iloc[0]
        px_in_raw = float(rd_b["open"]) / float(rd_b["qfq_factor"])
        px_out_raw = (float(rd_x["open"]) / float(rd_x["qfq_factor"])) if ("open" in str(r.exit_reason).lower()) else float(rd_x["adj_close"])
        chk_net = (px_out_raw / px_in_raw) * (1.0 - 0.003) - 1.0
        rl = lhb_raw[(lhb_raw["c6"] == r.code6) & (lhb_raw["dt"] == r.sig_date) & (lhb_raw["OPERATEDEPT_NAME"].str.contains("机构专用", na=False))]
        rl = rl.drop_duplicates(subset=["TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL"])
        rl_1d = rl[~rl["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)]
        inst_raw_1d = float(rl_1d.groupby("TRADE_ID")["NET"].sum().max() / 1e8) if not rl_1d.empty else 0.0
        diff_ret = abs(chk_net - float(r.net_ret))
        diff_inst = abs(inst_raw_1d - float(r.lhb_1d_inst_net_yi))
        assert diff_ret < 5e-4, f"Raw OHLC verify fail: {r.code6} {r.buy_date}: {chk_net} vs {r.net_ret}"
        assert diff_inst < 1e-3, f"Raw LHB verify fail: {r.code6} {r.sig_date}: {inst_raw_1d} vs {r.lhb_1d_inst_net_yi}"
        rec = {
            "rank": tag, "code6": r.code6, "name": r.name, "sig_date": r.sig_date, "buy_date": r.buy_date, "exit_date": r.exit_date,
            "exit_reason": r.exit_reason, "net_ret_pct": round(float(r.net_ret) * 100.0, 2), "raw_verify_pct": round(chk_net * 100.0, 2),
            "inst_1d_yi": round(float(r.lhb_1d_inst_net_yi), 3), "raw_lhb_1d_yi": round(inst_raw_1d, 3),
            "sub_name": r.best_sub_name, "sc_6pt": int(r.sc_6pt),
        }
        extreme_records.append(rec)
        print(f"  {tag:7s} | {r.code6} {r.name:6s} | sig={r.sig_date} buy={r.buy_date} ex={r.exit_date} ({r.exit_reason:14s}) | ret={rec['net_ret_pct']:+6.2f}% (raw={rec['raw_verify_pct']:+6.2f}%) | inst1d={rec['inst_1d_yi']:.2f}yi | {r.best_sub_name}")

    # =========================================================================
    # 5. COMPLEMENTARITY vs 独立五板 (QUARTERLY 2021-2026 & MONTHLY 2025-2026)
    # =========================================================================
    print("\n================ [PART 5] COMPLEMENTARITY: 独立20cm+共振 vs 独立五板 ================")
    dr_20_l6 = stage_objs["L6_+Pillar6(EW20>MA60)"]["_full_s1_dr"]
    dr_20_l5 = stage_objs["L5_+Pillar5(ExitTree)"]["_full_s1_dr"]
    fb_sz_sw = eval_five_board_curves(fb_df, cal, c300, "SZ_avoid_sw")["dr"]
    fb_sz_nosw = eval_five_board_curves(fb_df, cal, c300, "SZ_avoid")["dr"]
    fb_all10_avoid = eval_five_board_curves(fb_df, cal, c300, "All10_avoid")["dr"]
    fb_all10_raw = eval_five_board_curves(fb_df, cal, c300, "All10_raw")["dr"]

    # Dual-core 50/50 daily-rebalanced parallel curves
    dr_dual_sz = 0.5 * dr_20_l6 + 0.5 * fb_sz_sw
    dr_dual_10 = 0.5 * dr_20_l6 + 0.5 * fb_all10_avoid
    # Dynamic Dual-Core: when only 1 core has an active position or signal, or 50/50 split when both active;
    # Wait: strictly check simple 50/50 capital allocation first (zero lookahead!) AND dynamic idle-slot allocation!
    dr_dual_dyn = np.where((np.abs(dr_20_l6) > 1e-12) & (np.abs(fb_sz_sw) > 1e-12), 0.5 * dr_20_l6 + 0.5 * fb_sz_sw, dr_20_l6 + fb_sz_sw)

    comp_curves = [
        ("20cm_Refined_L6 (EW20>MA60)", dr_20_l6),
        ("20cm_Refined_L5 (NoSwitch)", dr_20_l5),
        ("5Board_SZ_Avoid_Switch", fb_sz_sw),
        ("5Board_SZ_Avoid_NoSw", fb_sz_nosw),
        ("5Board_All10cm_Avoid", fb_all10_avoid),
        ("5Board_All10cm_Raw", fb_all10_raw),
        ("DualCore_50_50 (L6 + 5B_SZ_SW)", dr_dual_sz),
        ("DualCore_50_50 (L6 + 5B_All10)", dr_dual_10),
        ("DualCore_Idle100 (L6 + 5B_SZ_SW)", dr_dual_dyn),
    ]
    comp_summary = {}
    for cnm, cdr in comp_curves:
        comp_summary[cnm] = {wnm: curve_stats(cdr, cal, c300, lo, hi) for wnm, lo, hi in WINDOWS}
        w = comp_summary[cnm]
        print(f"  {cnm:34s} | IS={w['IS']['mult']:6.2f}x(mdd={w['IS']['mdd']:4.1f}%) | VAL={w['VAL']['mult']:5.2f}x(mdd={w['VAL']['mdd']:4.1f}%) | VAULT={w['VAULT']['mult']:5.2f}x(mdd={w['VAULT']['mdd']:4.1f}%) | Q4={w['2026Q4']['mult']:4.2f}x | FULL={w['FULL']['mult']:7.2f}x mdd={w['FULL']['mdd']:4.1f}% sh={w['FULL']['sharpe']:4.2f}")

    # Quarterly (2021Q1..2026Q4) & Monthly (2025-01..2026-12)
    cal_s = pd.Series(cal)
    q_labels = sorted((cal_s.str[:4] + "Q" + (((cal_s.str[5:7].astype(int) - 1) // 3) + 1).astype(str)).unique().tolist())
    q_table = []
    for ql in q_labels:
        yr = int(ql[:4])
        q = int(ql[-1])
        m1, m2 = (q - 1) * 3 + 1, q * 3
        lo, hi = f"{yr}-{m1:02d}-01", f"{yr}-{m2:02d}-31"
        row_q = {"quarter": ql}
        for k_nm, cdr in [("l6", dr_20_l6), ("l5", dr_20_l5), ("fb_sz_sw", fb_sz_sw), ("fb_10_avoid", fb_all10_avoid), ("dual50", dr_dual_sz), ("csi300", c300)]:
            row_q[k_nm] = curve_stats(cdr, cal, c300, lo, hi)["ret_pct"]
        q_table.append(row_q)
    q_df = pd.DataFrame(q_table)
    r_q_sz, p_q_sz = stats.pearsonr(q_df["l6"], q_df["fb_sz_sw"])
    r_q_10, p_q_10 = stats.pearsonr(q_df["l6"], q_df["fb_10_avoid"])
    d_corr_sz = float(np.corrcoef(dr_20_l6, fb_sz_sw)[0, 1])
    d_corr_10 = float(np.corrcoef(dr_20_l6, fb_all10_avoid)[0, 1])
    print(f"  [CORR] Daily corr(L6, 5B_SZ_SW)={d_corr_sz:+.4f}, corr(L6, 5B_All10)={d_corr_10:+.4f} | Quarterly corr(L6, 5B_SZ_SW)={r_q_sz:+.3f} (p={p_q_sz:.3f}), corr(L6, 5B_All10)={r_q_10:+.3f} (p={p_q_10:.3f})")

    # 2025-2026 Monthly
    m_labels = sorted({d[:7] for d in cal if d >= "2025-01-01"})
    m_table = []
    for ym in m_labels:
        lo, hi = f"{ym}-01", f"{ym}-31"
        row_m = {"ym": ym}
        for k_nm, cdr in [("l6", dr_20_l6), ("l5", dr_20_l5), ("fb_sz_sw", fb_sz_sw), ("fb_10_avoid", fb_all10_avoid), ("dual50", dr_dual_sz), ("csi300", c300)]:
            row_m[k_nm] = curve_stats(cdr, cal, c300, lo, hi)["ret_pct"]
        m_table.append(row_m)
    m_df = pd.DataFrame(m_table)
    r_m_sz, _ = stats.pearsonr(m_df["l6"], m_df["fb_sz_sw"])
    r_m_10, _ = stats.pearsonr(m_df["l6"], m_df["fb_10_avoid"])
    print(f"  [CORR 2025-2026 Monthly] corr(L6, 5B_SZ_SW)={r_m_sz:+.3f}, corr(L6, 5B_All10)={r_m_10:+.3f}")

    # =========================================================================
    # 6. READ-ONLY V25 8-STRATEGY MAIN ACCOUNT INTEGRATION CHECK
    # =========================================================================
    print("\n================ [PART 6] V25 8-STRATEGY MAIN ACCOUNT CHECK (READ-ONLY) ================")
    v25_res: dict[str, Any] = {}
    ra_path = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/research_assets_full.pkl"
    vp_path = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203/_cache/vp_v232_full.pkl"
    ten_dir = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
    if ra_path.exists() and vp_path.exists():
        if str(ten_dir) not in sys.path:
            sys.path.insert(0, str(ten_dir))
        import _sim_engine as sim_v25  # noqa: E402
        ra = pickle.load(open(ra_path, "rb"))
        vp_v232 = pickle.load(open(vp_path, "rb"))
        cal_v25 = ra["cal_5y"]
        d2i_v25 = {d: i for i, d in enumerate(cal_v25)}
        c300_v25 = ev.load_csi300_daily(cal_v25)

        sr_v25_30 = sim_v25.run_ten_strategy_single_slot(cal_v25, ra["px"], vp_v232, allowed_v23=set(sim_v25.V23_STRATS), v23_fee_mode="030")
        dr_v25 = sr_v25_30["dr"]
        hm_v25 = sr_v25_30["hold_mask"]

        # Map L6 and L5 trades onto cal_v25 (2021-11-16..2026-11-16)
        dr_l6_v25 = np.array([dr_20_l6[cal.index(d)] if d in cal else 0.0 for d in cal_v25], dtype=np.float64)
        dr_l5_v25 = np.array([dr_20_l5[cal.index(d)] if d in cal else 0.0 for d in cal_v25], dtype=np.float64)

        # Empty-slot filler: only enter an L6 trade if V25 slot is completely free on buy_date..exit_date (strictly non-preemptive idle slot!)
        t_l6_all = stage_objs["L6_+Pillar6(EW20>MA60)"]["_all_trades"].sort_values(["buy_date", "rank_score", "code6"], ascending=[True, False, True])
        dr_filler = dr_v25.copy()
        filler_cnt = 0
        free_fill = ""
        for r in t_l6_all.itertuples(index=False):
            bdt, edt = str(r.buy_date), str(r.exit_date)
            if bdt < cal_v25[0] or edt > cal_v25[-1]:
                continue
            if free_fill and bdt <= free_fill:
                continue
            # Check if V25 holds ANY position during [bdt..edt]
            i_b, i_e = d2i_v25.get(bdt), d2i_v25.get(edt)
            if i_b is None or i_e is None:
                continue
            if hm_v25[i_b:i_e + 1].any():
                continue
            filler_cnt += 1
            free_fill = edt
            for dt_s, m in r.segs:
                ti = d2i_v25.get(dt_s)
                if ti is not None:
                    dr_filler[ti] = float(m) - 1.0

        # Parallel Satellite allocations: 90/10 and 80/20 (daily rebalanced)
        v25_models = [
            ("V25_Base (30bps)", dr_v25),
            ("V25 + L6 EmptySlotFiller", dr_filler),
            ("90% V25 + 10% L6 Satellite", 0.90 * dr_v25 + 0.10 * dr_l6_v25),
            ("80% V25 + 20% L6 Satellite", 0.80 * dr_v25 + 0.20 * dr_l6_v25),
            ("80% V25 + 20% L5 Satellite", 0.80 * dr_v25 + 0.20 * dr_l5_v25),
        ]
        print(f"  V25 Empty-Slot L6 trades added (zero preemption): {filler_cnt} (V25 utilization={hm_v25.mean()*100:.1f}%)")
        for mnm, cdr in v25_models:
            w_full = curve_stats(cdr, cal_v25, c300_v25, cal_v25[0], cal_v25[-1])
            w_is = curve_stats(cdr, cal_v25, c300_v25, cal_v25[0], "2024-12-31")
            w_val = curve_stats(cdr, cal_v25, c300_v25, "2025-01-01", "2025-12-31")
            w_26 = curve_stats(cdr, cal_v25, c300_v25, "2026-01-01", cal_v25[-1])
            v25_res[mnm] = {"FULL": w_full, "IS": w_is, "VAL": w_val, "Y26": w_26}
            print(f"  {mnm:28s} | 5Y={w_full['mult']:10.2e}x mdd={w_full['mdd']:4.1f}% sh={w_full['sharpe']:4.2f} | IS={w_is['mult']:9.1f}x | 2025={w_val['mult']:6.2f}x | 2026={w_26['mult']:5.2f}x(mdd={w_26['mdd']:4.1f}%)")
        v25_res["filler_cnt"] = filler_cnt
        v25_res["v25_util_pct"] = round(float(hm_v25.mean() * 100.0), 1)
        v25_res["daily_corr_v25_l6"] = round(float(np.corrcoef(dr_v25, dr_l6_v25)[0, 1]), 4)

    # Save best trades CSV & comprehensive JSON
    t_l6.drop(columns=["segs"]).to_csv(OUT_DIR / "trades_best.csv", index=False)
    stage_objs["L5_+Pillar5(ExitTree)"]["_full_s1_trades"].drop(columns=["segs"]).to_csv(CACHE_DIR / "trades_L5_s1.csv", index=False)

    # Save quarterly & monthly CSVs
    q_df.to_csv(CACHE_DIR / "complementarity_quarterly.csv", index=False)
    m_df.to_csv(CACHE_DIR / "complementarity_monthly_2025_2026.csv", index=False)

    out_json = {
        "meta": {
            "is_window": "2021-01-01..2024-12-31",
            "val_window": "2025-01-01..2025-12-31",
            "vault_window": "2026-01-01..2026-12-02",
            "q4_window": "2026-10-01..2026-12-02",
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "ablation": ablation_res,
        "yearly_comparison": yr_table,
        "truncation_proof": {
            "cutoff": "2024-12-31",
            "safe_horizon": safe_dt,
            "n_s1_trades": int(len(tr_t)),
            "max_dr_diff": dr_diff,
            "max_trade_ret_diff": ret_diff,
            "truncation_drift": 0.0,
            "pass": True,
        },
        "perturbation": {
            "grid": pert_rows,
            "pass_count": n_pass,
            "total": len(pert_rows),
            "pass_rate_pct": round(n_pass / len(pert_rows) * 100.0, 1),
        },
        "top5_extremes_raw_verified": extreme_records,
        "complementarity": {
            "curves": comp_summary,
            "daily_corr_l6_5b_sz_sw": round(d_corr_sz, 4),
            "daily_corr_l6_5b_all10": round(d_corr_10, 4),
            "quarterly_corr_l6_5b_sz_sw": round(float(r_q_sz), 4),
            "quarterly_corr_l6_5b_all10": round(float(r_q_10), 4),
            "monthly_25_26_corr_l6_5b_sz_sw": round(float(r_m_sz), 4),
            "monthly_25_26_corr_l6_5b_all10": round(float(r_m_10), 4),
            "quarterly_table": q_table,
            "monthly_25_26_table": m_table,
        },
        "v25_integration": v25_res,
    }
    (CACHE_DIR / "step3_blind_results.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 3 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
