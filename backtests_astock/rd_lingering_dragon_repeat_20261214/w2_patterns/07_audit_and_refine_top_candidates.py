#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""07_audit_and_refine_top_candidates.py — Deep D15, exTop1Stock, 150bps, S5.0 overlap & ±15% plateau audit."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
sys.path.insert(0, str(OUT_DIR))
import _common_26h2 as c26  # noqa: E402
import eval_lib as ev  # noqa: E402


def load_s5_overlap_sets() -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    p = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
    with open(p, "rb") as f:
        c = pickle.load(f)
    s5_all = pd.concat([c["v2_p13"], c["v3_clean"]], ignore_index=True)
    s5_trig = s5_all[~s5_all["is_untrig"].fillna(False)]
    all_pairs = set(zip(s5_trig["buy_date"].astype(str).str[:10], s5_trig["code6"].astype(str).str.zfill(6)))
    s20_pairs = set(zip(
        s5_trig.loc[s5_trig["sid"].astype(str).str.startswith("s_20cm"), "buy_date"].astype(str).str[:10],
        s5_trig.loc[s5_trig["sid"].astype(str).str.startswith("s_20cm"), "code6"].astype(str).str.zfill(6),
    ))
    return all_pairs, s20_pairs


def audit_candidate(
    u: pd.DataFrame, ctx: dict, s5_all: set, s5_20: set,
    pid: str, fam: str, name: str, era_scope: str,
    exit_mode: str, mask_fn: Callable[[pd.DataFrame, dict], pd.Series],
    base_p: dict, perturbs: list[dict], score_fn: Callable[[pd.DataFrame], pd.Series],
) -> tuple[dict[str, Any], pd.DataFrame]:
    exit_map = {
        "t1o": ("g_t1o", "ed_t1o", "hs_t1c"),
        "t1c": ("g_t1c", "ed_t1c", "hs_t1c"),
        "t3c": ("g_t3c", "ed_t3c", "hs_t3c"),
        "zt93": ("g_zt93", "ed_zt93", "hs_zt93"),
        "ma5": ("g_ma5", "ed_ma5", "hs_t3c"),
        "trail": ("g_trail", "ed_trail", "hs_t3c"),
    }
    gc, ec, hc = exit_map[exit_mode]
    m = mask_fn(u, base_p).fillna(False)
    sub = u.loc[m].copy()
    sub["_rank_score"] = score_fn(sub).astype(float)
    ws = list(ev.WINDOWS) + ([("DENSE_26Q4", "2026-10-19", "2026-12-11")] if "TGB" in pid else [])
    res = ev.eval_all_windows(sub, ctx["cal"], ctx["c3_ret"], gc, ec, hc, "_rank_score", windows=ws)

    # Exact overlaps with S5.0 (2025-2026 covered by S5 cache) & existing strategies
    pairs = list(zip(sub["date"].astype(str).str[:10], sub["code6"].astype(str).str.zfill(6)))
    ov_s5_2526 = sum(1 for (d, c) in pairs if d >= "2025-02-13" and (d, c) in s5_all)
    n_2526 = sum(1 for (d, _) in pairs if d >= "2025-02-13")
    ov_s20_2526 = sum(1 for (d, c) in pairs if d >= "2025-02-13" and (d, c) in s5_20)

    # Perturbation grid check
    p_pass = 0
    for pp in perturbs:
        mp = mask_fn(u, pp).fillna(False)
        sp = u.loc[mp].copy()
        if len(sp) < 5:
            continue
        sp["_rank_score"] = score_fn(sp).astype(float)
        r2 = ev.eval_window(sp, ctx["cal"], ctx["c3_ret"], "2025-01-01", "2025-12-31", gc, ec, hc, "_rank_score")
        r3 = ev.eval_window(sp, ctx["cal"], ctx["c3_ret"], "2026-01-01", "2026-12-11", gc, ec, hc, "_rank_score")
        r4 = ev.eval_window(sp, ctx["cal"], ctx["c3_ret"], "2026-07-01", "2026-12-11", gc, ec, hc, "_rank_score")
        if era_scope == "5Y_PERMANENT":
            r1 = ev.eval_window(sp, ctx["cal"], ctx["c3_ret"], "2021-11-01", "2024-10-31", gc, ec, hc, "_rank_score")
            ok = (r1["dew_avg80%"] > 0 and r2["dew_avg80%"] > 0 and r3["dew_avg80%"] > 0 and r3["s1_nav80x"] > 1.0)
        elif era_scope == "TRANSIENT_2025_2026":
            ok = (r2["dew_avg80%"] > 0 and r3["dew_avg80%"] > 0 and r2["s1_nav80x"] > 1.0 and r3["s1_nav80x"] > 1.0)
        else:  # TRANSIENT_2026
            ok = (r3["dew_avg80%"] > 0 and r4["dew_avg80%"] > 0 and r3["s1_nav80x"] > 1.0 and r4["s1_nav80x"] > 1.0)
        if ok:
            p_pass += 1

    # Check top stock symbol sensitivity over target window
    target_sub = sub if era_scope == "5Y_PERMANENT" else (sub[sub["date"] >= "2025-01-01"] if era_scope == "TRANSIENT_2025_2026" else sub[sub["date"] >= "2026-01-01"])
    t_ds = "2021-11-01" if era_scope == "5Y_PERMANENT" else ("2025-01-01" if era_scope == "TRANSIENT_2025_2026" else "2026-01-01")
    r_tgt = ev.eval_window(target_sub, ctx["cal"], ctx["c3_ret"], t_ds, "2026-12-11", gc, ec, hc, "_rank_score")

    row = {
        "pid": pid, "family": fam, "name": name, "era_scope": era_scope, "exit_mode": exit_mode,
        "perturb_pass": f"{p_pass}/{len(perturbs)}",
        "ov_shigh%": round(float(sub["is_shigh_d1"].mean() * 100), 2),
        "ov_abn12%": round(float(sub["is_abn12_pool"].mean() * 100), 2),
        "ov_duli4b%": round(float(sub["is_duli4b_pool"].mean() * 100), 2),
        "ov_core30%": round(float(sub["is_core30_pool"].mean() * 100), 2),
        "ov_f064%": round(float(sub["is_f064_pool"].mean() * 100), 2),
        "ov_s5_main_2526%": round(ov_s5_2526 / max(n_2526, 1) * 100, 2),
        "ov_s5_20cm_2526%": round(ov_s20_2526 / max(n_2526, 1) * 100, 2),
        "tgt_top_stock": r_tgt.get("s1_top_stock", ""),
        "tgt_s1_nav80x": r_tgt.get("s1_nav80x", 1.0),
        "tgt_s1_ex_top_stock_nav80x": r_tgt.get("s1_ex_top_stock_nav80x", 1.0),
        "tgt_s1_nav120x": r_tgt.get("s1_nav120x", 1.0),
        "tgt_s1_nav150x": r_tgt.get("s1_nav150x", 1.0),
    }
    for wn, md in res.items():
        for mk, mv in md.items():
            row[f"{wn}__{mk}"] = mv

    sub["pattern_id"] = pid
    sub["family"] = fam
    sub["era_scope"] = era_scope
    sub["exit_mode"] = exit_mode
    sub["gross_ret"] = sub[gc]
    sub["exit_date"] = sub[ec]
    sub["exit_hhmm"] = sub["eh_zt93"] if exit_mode == "zt93" else 1500
    sub["hs_hold_ret"] = sub[hc]
    return row, sub


def attach_mtm_json(trades: pd.DataFrame, ctx: dict) -> pd.DataFrame:
    """Compute exact daily MTM pairs JSON for top_candidates_trades.parquet (needed by w3_integration)."""
    import pyarrow.parquet as pq
    codes = set(trades["code6"].astype(str).str.zfill(6).unique())
    sfc = pq.read_table(
        c26.SFC_PQ, columns=["date", "code6", "open", "close", "adj_close", "qfq_factor"],
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-10-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(codes)].sort_values(["code6", "date"], kind="mergesort")
    stk = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        stk[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "close": g["close"].to_numpy(float),
            "adj_c": g["adj_close"].to_numpy(float), "qfs": g["qfq_factor"].to_numpy(float),
        }
    mtms = []
    for r in trades.itertuples(index=False):
        c6, bd, ed = str(r.code6).zfill(6), str(r.date)[:10], str(r.exit_date)[:10]
        gr = float(r.gross_ret) if pd.notna(r.gross_ret) else np.nan
        s = stk.get(c6)
        if s is None or not ed or not np.isfinite(gr):
            mtms.append("[]")
            continue
        b0 = s["d2i"].get(bd)
        ex_k = s["d2i"].get(ed)
        if b0 is None or ex_k is None or ex_k < b0:
            mtms.append("[]")
            continue
        qf0 = float(s["qfs"][b0]) if float(s["qfs"][b0]) > 0 else 1.0
        buy_adj = float(s["open"][b0]) / qf0
        ex_adj = buy_adj * (1.0 + gr)
        segs = c26.build_daily_mtm_segs(s["dates"], s["adj_c"], b0, ex_k, buy_adj, ex_adj, 0.0080)
        mtms.append(json.dumps(segs))
    trades["mtm_pairs_json"] = mtms
    return trades


def run_all_candidates():
    t0 = time.time()
    ctx = c26.load_market_context()
    u = pd.read_parquet(CACHE_DIR / "univ_full_pit.parquet")
    s5_all, s5_20 = load_s5_overlap_sets()

    # Candidate definitions (covering winning 5Y & transient patterns across Families A, B, C, E, F)
    cands = [
        # 1. Family A (5Y permanent): 20cm sharp drop deep-open dip
        ("C1_FamA_20cm_DeepDip_ZT93", "Family_A", "20cm高标断板1至5日昨大跌<=-7%深水[-8%,-2%]承接(zt93)", "5Y_PERMANENT", "zt93",
         lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                      & (d["mkt"] == "20cm") & (d["t1_ds_zt"].between(1, int(p["ds"])))
                      & (d["t1_ret"] <= p["drop"]) & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
         {"ds": 5, "drop": -0.07, "op_lo": -0.08, "op_hi": -0.02},
         [{"ds": 4, "drop": -0.06, "op_lo": -0.07, "op_hi": -0.015},
          {"ds": 6, "drop": -0.08, "op_lo": -0.09, "op_hi": -0.025},
          {"ds": 5, "drop": -0.07, "op_lo": -0.075, "op_hi": -0.015},
          {"ds": 3, "drop": -0.07, "op_lo": -0.08, "op_hi": -0.02},
          {"ds": 5, "drop": -0.065, "op_lo": -0.085, "op_hi": -0.025},
          {"ds": 5, "drop": -0.075, "op_lo": -0.08, "op_hi": -0.02},
          {"ds": 5, "drop": -0.09, "op_lo": -0.08, "op_hi": -0.02}],
         lambda d: -d["t1_ret"] * 100.0),

        # 1b. Family A broader (-5% drop, -5%..-1% open)
        ("C1b_FamA_20cm_DeepDip_Broad", "Family_A", "20cm高标断板1至5日昨跌<=-5%低开[-5%,-1%]承接(zt93)", "5Y_PERMANENT", "zt93",
         lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                      & (d["mkt"] == "20cm") & (d["t1_ds_zt"].between(1, int(p["ds"])))
                      & (d["t1_ret"] <= p["drop"]) & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
         {"ds": 5, "drop": -0.05, "op_lo": -0.05, "op_hi": -0.01},
         [{"ds": 4, "drop": -0.045, "op_lo": -0.045, "op_hi": -0.008},
          {"ds": 6, "drop": -0.055, "op_lo": -0.055, "op_hi": -0.012},
          {"ds": 5, "drop": -0.05, "op_lo": -0.06, "op_hi": -0.01}],
         lambda d: -d["t1_ret"] * 100.0),

        # 2. Family B (5Y permanent): 20cm horizontal platform vol-expand gap-up
        ("C2_FamB_20cm_Plat_VolExp_Gap", "Family_B", "20cm横盘抗跌(3-20天回撤<=15%)+昨放量阳+高开[+2%,+6%]", "5Y_PERMANENT", "t1c",
         lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                      & (d["mkt"] == "20cm") & (d["t1_ds_zt"].between(3, int(p["ds"])))
                      & (d["t1_dd_from_peak25"] >= p["dd"]) & (d["t1_dist_ma20"] >= -0.02)
                      & (d["t1_amt_vs_ma5"] >= p["ve"]) & (d["t1_ret"] > 0.0)
                      & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
         {"ds": 20, "dd": -0.15, "ve": 1.3, "op_lo": 0.02, "op_hi": 0.06},
         [{"ds": 17, "dd": -0.13, "ve": 1.15, "op_lo": 0.017, "op_hi": 0.052},
          {"ds": 23, "dd": -0.17, "ve": 1.45, "op_lo": 0.023, "op_hi": 0.065},
          {"ds": 20, "dd": -0.20, "ve": 1.3, "op_lo": 0.02, "op_hi": 0.06},
          {"ds": 20, "dd": -0.15, "ve": 1.2, "op_lo": 0.015, "op_hi": 0.055},
          {"ds": 20, "dd": -0.15, "ve": 1.4, "op_lo": 0.02, "op_hi": 0.06},
          {"ds": 18, "dd": -0.18, "ve": 1.3, "op_lo": 0.02, "op_hi": 0.06}],
         lambda d: d["t1_amt_vs_ma5"].fillna(0.0)),

        # 2b. Family B (2025-2026 transient, all boards 10cm+20cm)
        ("C2b_FamB_All_Plat_VolExp_Gap", "Family_B", "全市场高标横盘抗跌(3-20天回撤<=18%)+昨放量阳+高开[+2%,+6%](25+暂态)", "TRANSIENT_2025_2026", "t1c",
         lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                      & (d["t1_ds_zt"].between(3, int(p["ds"])))
                      & (d["t1_dd_from_peak25"] >= p["dd"]) & (d["t1_dist_ma20"] >= -0.02)
                      & (d["t1_amt_vs_ma5"] >= p["ve"]) & (d["t1_ret"] > 0.0)
                      & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
         {"ds": 20, "dd": -0.18, "ve": 1.3, "op_lo": 0.02, "op_hi": 0.06},
         [{"ds": 17, "dd": -0.15, "ve": 1.15, "op_lo": 0.017, "op_hi": 0.052},
          {"ds": 23, "dd": -0.21, "ve": 1.45, "op_lo": 0.023, "op_hi": 0.065},
          {"ds": 20, "dd": -0.15, "ve": 1.3, "op_lo": 0.02, "op_hi": 0.06},
          {"ds": 20, "dd": -0.20, "ve": 1.2, "op_lo": 0.018, "op_hi": 0.055}],
         lambda d: d["t1_amt_vs_ma5"].fillna(0.0)),

        # 3. Family C (2025-2026 transient): Abn-controlled wave2/rebound (ds_zt 3..18, 0<abn<=12/15, shrink)
        ("C3_FamC_AbnCtrl_Wave2_T3C", "Family_C", "控异动(0<余量<=12%,断板3-18天)+缩量<=0.9+[-4%,+2%](T+3,25+暂态)", "TRANSIENT_2025_2026", "t3c",
         lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"]
                      & (~d["t1_zdjk_active"].fillna(False)) & (d["t1_reg_letter_10d"].fillna(0) == 0)
                      & (d["t1_halt_10d"].fillna(0) == 0) & (~d["t1_tox_90d"].fillna(False)) & (d["t1_space_10d"] > 0.0)
                      & (d["t1_ds_zt"].between(3, int(p["ds"])))
                      & (d["t1_min_abn_space"] > 0.0) & (d["t1_min_abn_space"] <= p["abn"])
                      & (d["t1_amt_vs_ma5"] <= p["vol"]) & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
         {"ds": 18, "abn": 12.0, "vol": 0.90, "op_lo": -0.04, "op_hi": 0.02},
         [{"ds": 15, "abn": 10.5, "vol": 0.80, "op_lo": -0.035, "op_hi": 0.015},
          {"ds": 20, "abn": 13.5, "vol": 1.00, "op_lo": -0.045, "op_hi": 0.025},
          {"ds": 18, "abn": 15.0, "vol": 0.90, "op_lo": -0.04, "op_hi": 0.02},
          {"ds": 18, "abn": 12.0, "vol": 0.90, "op_lo": -0.03, "op_hi": 0.03},
          {"ds": 18, "abn": 12.0, "vol": 0.85, "op_lo": -0.05, "op_hi": 0.03}],
         lambda d: 20.0 - d["t1_min_abn_space"]),

        # 3b. Family C A4-compliant variant? Test abn in (18%, 30%] for comparison
        ("C3b_FamC_Abn18_30_Safe", "Family_C", "合规控异动(18%<余量<=30%,断板3-18天)+缩量+[-4%,+2%](T+3对照)", "TRANSIENT_2025_2026", "t3c",
         lambda d, p: d["is_species1"] & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                      & (d["t1_ds_zt"].between(3, 18)) & (d["t1_min_abn_space"].between(18.01, 30.0))
                      & (d["t1_amt_vs_ma5"] <= 0.90) & (d["open_ret"].between(-0.04, 0.02)),
         {"abn": 30.0}, [], lambda d: 35.0 - d["t1_min_abn_space"]),

        # 4. Family E (2026 transient): ZYDL flat/red rebound & contrarian dip
        ("C4_FamE_ZYDL_FlatOpen_T3C", "Family_E", "紫阳东路昨净买>0+次日平开至微红[-2%,+2%](T+3,2026阶段)", "TRANSIENT_2026", "t3c",
         lambda d, p: (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                      & (d["t1_zydl_net_w"].fillna(0.0) > p["net"]) & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
         {"net": 0.0, "op_lo": -0.02, "op_hi": 0.02},
         [{"net": 500.0, "op_lo": -0.017, "op_hi": 0.017},
          {"net": 0.0, "op_lo": -0.023, "op_hi": 0.023},
          {"net": 0.0, "op_lo": -0.015, "op_hi": 0.015},
          {"net": 1000.0, "op_lo": -0.02, "op_hi": 0.02}],
         lambda d: d["t1_zydl_net_w"].fillna(0.0)),

        ("C4b_FamE_ZYDL_DropDip_T1C", "Family_E", "紫阳东路昨逆势净买>=500万且昨跌<=-2%(T+1,2026阶段)", "TRANSIENT_2026", "t1c",
         lambda d, p: (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                      & (d["t1_zydl_net_w"].fillna(0.0) >= p["net"]) & (d["t1_ret"] <= p["drop"])
                      & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
         {"net": 500.0, "drop": -0.02, "op_lo": -0.06, "op_hi": 0.04},
         [{"net": 400.0, "drop": -0.015, "op_lo": -0.055, "op_hi": 0.035},
          {"net": 600.0, "drop": -0.025, "op_lo": -0.065, "op_hi": 0.045},
          {"net": 0.0, "drop": -0.03, "op_lo": -0.06, "op_hi": 0.04}],
         lambda d: d["t1_zydl_net_w"].fillna(0.0)),

        # 5. Family F (2025.02+ transient): TGB <=09:25 core conviction + bullish + no bear
        ("C5_FamF_TGB_CoreBull_NoBear", "Family_F", "淘股吧<=09:25核心盯盘+看多且零看空[-3%,+2%](2025.02+暂态)", "TRANSIENT_2025_2026", "t1c",
         lambda d, p: (d["date"] >= "2025-02-12") & (~d["is_shigh_d1"]) & d["buyable_open"] & d["a14_pass"]
                      & (d["tgb_conv_core_cnt"].fillna(0.0) >= 1) & (d["tgb_pure_bull_cnt"].fillna(0.0) >= 1)
                      & (d["tgb_bear_cnt"].fillna(0.0) == 0) & (d["open_ret"].between(p["op_lo"], p["op_hi"])),
         {"op_lo": -0.03, "op_hi": 0.02},
         [{"op_lo": -0.025, "op_hi": 0.017}, {"op_lo": -0.035, "op_hi": 0.023}, {"op_lo": -0.03, "op_hi": 0.015}, {"op_lo": -0.04, "op_hi": 0.02}],
         lambda d: d["tgb_conv_core_cnt"].fillna(0.0) + d["tgb_pure_bull_cnt"].fillna(0.0)),
    ]

    mat_rows = []
    trade_dfs = []
    for pid, fam, name, era, em, mfn, bp, pgrid, sfn in cands:
        row, sub = audit_candidate(u, ctx, s5_all, s5_20, pid, fam, name, era, em, mfn, bp, pgrid, sfn)
        mat_rows.append(row)
        trade_dfs.append(sub)

    all_trades = pd.concat(trade_dfs, ignore_index=True)
    all_trades = attach_mtm_json(all_trades, ctx)
    # Standardize columns for w3_integration
    all_trades["buy_date"] = all_trades["date"]
    all_trades["sig_date"] = all_trades["t1_date"]
    all_trades["buy_hhmm"] = 925
    all_trades["score"] = all_trades["_rank_score"]
    all_trades["net_ret_080"] = all_trades["gross_ret"] - 0.0080
    all_trades["net_ret_120"] = all_trades["gross_ret"] - 0.0120

    keep_cols = [
        "pattern_id", "family", "era_scope", "exit_mode",
        "buy_date", "sig_date", "buy_hhmm", "exit_date", "exit_hhmm",
        "code6", "name", "mkt", "score", "gross_ret", "net_ret_080", "net_ret_120",
        "hs_hold_ret", "mtm_pairs_json", "t1_mkt_t",
        "is_species1", "is_species2", "t1_ds_zt", "t1_min_abn_space", "a14_pass",
        "is_shigh_d1", "is_abn12_pool", "is_duli4b_pool", "is_core30_pool", "is_f064_pool",
    ]
    all_trades[keep_cols].to_parquet(OUT_DIR / "top_candidates_trades.parquet", index=False)

    # Combine with raw falsified rows into pattern_matrix_5y.csv
    raw_mat = pd.read_csv(CACHE_DIR / "raw_abcdef_matrix.csv").drop_duplicates("pid")
    raw_mat["status"] = "FALSIFIED_OR_RAW"
    cand_df = pd.DataFrame(mat_rows)
    cand_df["status"] = "TOP_CANDIDATE"
    # Merge Family G summary rows too
    fam_g = pd.read_csv(CACHE_DIR / "famG_5m_matrix.csv")
    fam_g["family"] = "Family_G"
    fam_g["era_scope"] = "5Y"
    fam_g["status"] = "FALSIFIED_5M"

    full_mat = pd.concat([cand_df, raw_mat, fam_g], ignore_index=True)
    full_mat.to_csv(OUT_DIR / "pattern_matrix_5y.csv", index=False)

    print(f"Exported top_candidates_trades.parquet ({len(all_trades)} rows) & pattern_matrix_5y.csv ({len(full_mat)} rows) in {time.time()-t0:.1f}s")
    disp = [
        "pid", "era_scope", "exit_mode", "perturb_pass",
        "P1_21_24__n", "P1_21_24__dew_avg80%", "P1_21_24__s1_nav80x",
        "P2_2025__n", "P2_2025__dew_avg80%", "P2_2025__s1_nav80x",
        "P3_2026__n", "P3_2026__dew_avg80%", "P3_2026__s1_nav80x",
        "P4_26H2__n", "P4_26H2__dew_avg80%", "P4_26H2__s1_nav80x",
        "tgt_top_stock", "tgt_s1_nav80x", "tgt_s1_ex_top_stock_nav80x", "tgt_s1_nav120x", "tgt_s1_nav150x",
        "ov_s5_main_2526%", "ov_s5_20cm_2526%", "ov_abn12%", "ov_core30%",
    ]
    print(cand_df[disp].to_string(index=False))


if __name__ == "__main__":
    run_all_candidates()
