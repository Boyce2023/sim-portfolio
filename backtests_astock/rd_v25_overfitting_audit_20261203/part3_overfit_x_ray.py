#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
part3_overfit_x_ray.py — Per-Strategy Overfitting Vulnerability Scorecard (Part 3)
and 10-Trade Block-Bootstrap Statistical Honesty Check (Part 4).
Zero yfinance (D12). Read-only on upstream caches.
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json, math, pickle, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

AUDIT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
if str(SIM / "scripts") not in sys.path:
    sys.path.insert(0, str(SIM / "scripts"))
import fast_4to5_today as f45

# Transparent explicit rule/factor/gate inventory directly mapped to strategy_astock.md & scanner code
DOF_BREAKDOWN = {
    "1to2": {
        "hard_gates": 14,          # non-ST, 1st board, non-yizi, mcap 18-220, to<=20, close<=60, zt20/pos20, !earn, !notice_bad, !event_basket, !dying_pulse, p_sz<=35, tight>=37, nuclear/freeze
        "base_scoring": 29,        # 13 theme prior/spear/outsider + 13 s_q_base + clean_brk60 + is_ht + has_ir
        "overlay_rules": 15,       # climax(3), tot_thr(2), v18_dom_t3, fb20_cln(2), auc_bonus(5), yizi_gran(7 branches -> 4 bins), roll20_ho_zt, big_yizi>90, V19 fallback295
        "causal_ml": 0,
        "exit_rules": 6,           # 11:30 trig, weak_0925, D3 10:30 vwap, M1_exempt(3conds), 14:30 zhaban, 3b_exempt
    },
    "2to3": {
        "hard_gates": 7,           # pure 2b, prev!=yizi, buyable_open, [-6.5%,2.5%], !tox90, !reg10, plate_sz<15
        "base_scoring": 18,        # 18 integer scoring items
        "overlay_rules": 1,        # mkt10<45 gating for causal overlay
        "causal_ml": 10,           # 10 dynamic pairwise factors in m2_pair_cold45_d15
        "exit_rules": 5,           # D3 unseal 10:30 4-bar vwap, >=13:30 3-bar vwap & <=-2%, >9.2% TP, 13:45 8.5->6.5, first true-yang exempt
    },
    "3to4": {
        "hard_gates": 4,           # D3 non-yizi & reopen>=1, [3%,9.2%], !tox90, !reg10
        "base_scoring": 22,        # 22 integer factors (10 pos + 12 neg)
        "overlay_rules": 6,        # RD049 X/Y thresholds + L2/L3(99+af03) + L4(102+af03) + P2(pos750<0.50)
        "causal_ml": 5,            # 5 4-way rules (from 10 base_meta atoms) in m4_4way_bl15
        "exit_rules": 12,          # 10:30 trig, weak_0925(0.5%), >=10:00 reopen>=2 & vwap, 7 risk factors, 13:45(8.5->6.5/8.0), risk7==0 true-yang exempt
    },
    "4to5": {
        "hard_gates": 7,           # 4b non-ST, [2%,7.5%], headroom>=12%, !d4_blown_pm, !tox90, !reg10, Pos5 empty fill
        "base_scoring": 16,        # F49(2), F58, status, rival, left_gene(4), lhb(4), env(5->3+calendar 3) = ~19 -> conservatively 16 distinct terms
        "overlay_rules": 0,
        "causal_ml": 0,
        "exit_rules": 5,           # D0 weak 09:25 cut, 13:45 8.5->6.5/5.0, true-yang exempt, dt_defer
    },
    "pry": {
        "hard_gates": 9,           # 10cm non-ST, >=2yuan, !tox90, touch_dt & !is_dt, zt20==0, ma20<-15%, dd20>20%, [0%,+5%], P2(mkt10>=50 or dt>=100)
        "base_scoring": 10,        # 10 integer scoring factors
        "overlay_rules": 0,
        "causal_ml": 0,
        "exit_rules": 8,           # 09:25 zt<5 cut, D0 dt cut, T+1 -1.5% cut, CLV>=0.70, dt<10, cap 18%, T+2 dyn clip, T+3/T+4 ladder
    },
    "20cm": {
        "hard_gates": 10,          # 30/688/689, age>10, close>=2, non-ST, !tox90, !reg10, prev non-yizi 1st board, amt>=1e8, [-10%,-3%], mkt20<16 halt
        "base_scoring": 9,         # F01..F09
        "overlay_rules": 4,        # V23.1 S_20cm_Theme (M1_nosiphon, M1_orphan, M2_dead, M4_peers<-2%)
        "causal_ml": 28,           # stack_c50_avg: card_cb(10) + card_mn(10) + card_3w(8 rules)
        "exit_rules": 8,           # 4-branch tree + inst_dt(3 conds) + 0.30% buf + V23.2 13:15 trail(8%,3.5pp,vwap)
    },
    "high": {
        "hard_gates": 10,          # >=4b top/PoolB, broken&true_yang, to<=35%, !reg10, !tox90, ex_reg5<2, lh<3, [-6.5%,4.5%], us_drop<-3%, Early_Launch_D1_D3
        "base_scoring": 22,        # 21 static + op2
        "overlay_rules": 2,        # V23.1 M1 pioneer sweet zone (4%, 22%] +6
        "causal_ml": 0,            # high_drop_cols (0 active as of 2026-11-11; mechanism itself=1 cold40 toggle)
        "exit_rules": 4,           # 09:25 vs 11:30 op*1.015, 93% 10d/30d double-dev, first true-yang exempt
    },
    "fangong": {
        "hard_gates": 12,          # 4 T0_TAPE triggers (3 idx, up>=82%, dd60<=-6%, cd>8d) + 8 stock gates (20cm, age>=30, >=1.5, amt20>=2e8, dd60<=-20%, r1>=5%, ushadow<25%, gap[-3,6))
        "base_scoring": 5,         # M4_PureTape_Integer (4 bins + tie)
        "overlay_rules": 5,        # S_Fangong_Theme 5 factors
        "causal_ml": 0,
        "exit_rules": 2,           # fixed 5d hold 15:00 + preempt by 1-7
    },
}


def metric_pack(r: np.ndarray) -> dict:
    n = len(r)
    if n == 0:
        return {"n": 0, "wr_pct": None, "mean_pct": None, "med_pct": None, "ex3_mean_pct": None, "ex5_mean_pct": None, "sharpe_tr": None}
    wr = float((r > 0).mean() * 100.0)
    mn = float(r.mean() * 100.0)
    md = float(np.median(r) * 100.0)
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    sh = float(r.mean() / sd) if sd > 1e-12 else 0.0
    sr = np.sort(r)
    ex3 = float(sr[:-3].mean() * 100.0) if n > 5 else None
    ex5 = float(sr[:-5].mean() * 100.0) if n > 7 else None
    return {
        "n": int(n),
        "wr_pct": round(wr, 2),
        "mean_pct": round(mn, 2),
        "med_pct": round(md, 2),
        "ex3_mean_pct": round(ex3, 2) if ex3 is not None else None,
        "ex5_mean_pct": round(ex5, 2) if ex5 is not None else None,
        "sharpe_tr": round(sh, 3),
    }


def eval_cliff_df(df: pd.DataFrame, sc_col: str, ret_col: str, thr_list: list[float], prod_thr: float) -> dict:
    sc = df[sc_col].to_numpy(float)
    rt = df[ret_col].to_numpy(float)
    ok = np.isfinite(sc) & np.isfinite(rt)
    sc, rt = sc[ok], rt[ok]
    cum_rows = []
    for t in thr_list:
        m = sc >= t
        r = rt[m]
        cum_rows.append({
            "cutoff": float(t),
            "is_prod": bool(abs(t - prod_thr) < 1e-6),
            "n": int(len(r)),
            "wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else None,
            "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None,
            "med_pct": round(float(np.median(r) * 100.0), 2) if len(r) else None,
        })
    # Incremental bins around prod_thr
    step = abs(thr_list[1] - thr_list[0]) if len(thr_list) >= 2 else 1.0
    bins = [
        ("below_far", -1e9, thr_list[0]),
        ("just_below", thr_list[0], prod_thr),
        ("just_above", prod_thr, thr_list[-1]),
        ("high_tail", thr_list[-1], 1e9),
    ]
    bin_rows = []
    for lbl, lo, hi in bins:
        m = (sc >= lo) & (sc < hi)
        r = rt[m]
        bin_rows.append({
            "bin": lbl,
            "range": f"[{lo if lo>-1e8 else '-inf'}, {hi if hi<1e8 else '+inf'})",
            "n": int(len(r)),
            "wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else None,
            "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None,
        })
    # Spearman correlation between score & return above thr_list[0]
    sub_m = sc >= thr_list[0]
    corr = float(pd.Series(sc[sub_m]).corr(pd.Series(rt[sub_m]), method="spearman")) if sub_m.sum() >= 10 else None
    return {"cumulative": cum_rows, "bins": bin_rows, "spearman_above_low_cut": round(corr, 4) if corr is not None and np.isfinite(corr) else None}


def main() -> None:
    t0 = time.time()
    c_full = pickle.load(open(SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/research_assets_full.pkl", "rb"))
    vp232 = pickle.load(open(SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203/_cache/vp_v232_full.pkl", "rb"))
    st2 = pickle.load(open(SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203/_cache/stage2_trades_030.pkl", "rb"))
    rd38 = pickle.load(open(SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl", "rb"))
    feat = pickle.load(open(SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl", "rb"))

    p6 = vp232["pools_by_fee"]["030"]["pool6"].copy()
    ep45 = vp232["pools_by_fee"]["030"]["ep45"].copy()
    fg_df = vp232["pools_by_fee"]["030"]["fangong"].copy()
    stand_all = pd.concat([p6, ep45, fg_df], ignore_index=True)
    stand_all["strat_key"] = stand_all["strategy"].replace({"jiushi": "fangong"})

    v25_slot = st2["00_V232_Base"].copy()
    v25_slot["strat_key"] = v25_slot["strategy"].replace({"jiushi": "fangong"})

    # Prepare full pre-cutoff pools for cliff test
    # 1. 3to4, 2to3, 1to2, pry, 20cm, high in rd38['pools_ext']
    pre_pools = {}
    for st in ["3to4", "2to3", "1to2", "pry", "20cm", "high"]:
        df = rd38["pools_ext"][st].copy()
        df = df[df["can_buy_hygiene"].fillna(True) & df["buy_date"].between("2021-11-16", "2026-11-16")].copy()
        df["c6"] = df["code"].astype(str).str.zfill(6)
        if st == "3to4":
            vc = rd38["other5_variants"]["3to4"]["m4_4way_bl15"]
            full_df = rd38["pools_ext"][st]
            m_arr = vc["mask"] if vc["mask"] is not None else np.ones(len(full_df), dtype=bool)
            full_df = full_df.assign(audit_score=vc["score"], m_ok=m_arr)
            df = full_df[full_df["can_buy_hygiene"].fillna(True) & full_df["m_ok"] & full_df["buy_date"].between("2021-11-16", "2026-11-16")].copy()
        elif st == "2to3":
            vc = rd38["other5_variants"]["2to3"]["m2_pair_cold45_d15"]
            full_df = rd38["pools_ext"][st]
            m_arr = vc["mask"] if vc["mask"] is not None else np.ones(len(full_df), dtype=bool)
            full_df = full_df.assign(audit_score=vc["score"], m_ok=m_arr)
            df = full_df[full_df["can_buy_hygiene"].fillna(True) & full_df["m_ok"] & full_df["buy_date"].between("2021-11-16", "2026-11-16")].copy()
        elif st == "1to2":
            df["audit_score"] = df["orig_score"].astype(float)
        elif st == "pry":
            vc = rd38["other5_variants"]["pry"]["m1_skip_cold50"]
            full_df = rd38["pools_ext"][st]
            m_arr = vc["mask"] if vc["mask"] is not None else np.ones(len(full_df), dtype=bool)
            full_df = full_df.assign(audit_score=vc["score"], m_ok=m_arr)
            df = full_df[full_df["can_buy_hygiene"].fillna(True) & full_df["m_ok"] & full_df["buy_date"].between("2021-11-16", "2026-11-16")].copy()
        elif st == "20cm":
            full_df = rd38["pools_ext"][st].copy()
            full_df["c6"] = full_df["code"].astype(str).str.zfill(6)
            sc20_b = np.where(full_df["buy_date"] < "2023-01-03", full_df["orig_score"].to_numpy(float), rd38["sc20_aligned"]["stack_c50_avg"])
            m20 = full_df[["buy_date", "c6"]].merge(feat["20cm"][["buy_date", "c6", "delta_thm"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
            full_df["audit_score"] = sc20_b + m20["delta_thm"].fillna(0.0).to_numpy(float)
            df = full_df[full_df["can_buy_hygiene"].fillna(True) & full_df["buy_date"].between("2021-11-16", "2026-11-16") & (full_df["audit_score"] > -500)].copy()
        elif st == "high":
            full_df = rd38["pools_ext"][st].copy()
            full_df["c6"] = full_df["code"].astype(str).str.zfill(6)
            sc_v21 = rd38["other5_variants"]["high"]["m1_causal_cold_drop40_t0"]["score"]
            mhi = full_df[["buy_date", "c6"]].merge(feat["high"][["buy_date", "c6", "dual_mine_ok", "score_v231"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
            full_df["audit_score"] = mhi["score_v231"].fillna(pd.Series(sc_v21)).to_numpy(float)
            full_df["dm_ok"] = mhi["dual_mine_ok"].fillna(True).to_numpy(bool)
            df = full_df[full_df["can_buy_hygiene"].fillna(True) & full_df["dm_ok"] & full_df["buy_date"].between("2021-11-16", "2026-11-16")].copy()
        pre_pools[st] = df

    # 2. 4to5 from w2_4to5_enriched_master.parquet
    df45_raw = pd.read_parquet(SIM / "backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
    df45_sub = df45_raw[(df45_raw["buy_date"] >= "2021-11-16") & (df45_raw["buy_date"] <= "2026-11-16") & (df45_raw["B6_auc_sweet_2_7_bought"] == 1)].copy()
    holders_raw = json.load(open(f45.HOLDERS_PATH, encoding="utf-8"))
    sc45_list = []
    for r in df45_sub.to_dict("records"):
        c6 = str(r["code"]).zfill(6)
        sd = str(r.get("sig_date", r["buy_date"]))[:10]
        h_recs = [x for x in holders_raw.get(c6, []) if isinstance(x, (list, tuple)) and len(x) > 2 and str(x[0]) <= sd]
        lock = float(max(h_recs, key=lambda x: str(x[1]))[2]) if h_recs else float(r.get("lock_top10", 0.0) or 0.0)
        cand_in = {
            **r, "code": c6, "lock_top10": lock,
            "tight_px": float(r["B6_auc_sweet_2_7_px"]) * (1.0 + float(r.get("tighter_headroom_pit", 0.0) or 0.0)),
            "has_tox_strict": bool(r.get("has_tox_notice", False) or r.get("tox_strict", False)),
            "has_stock_reg": bool(r.get("f_s_reg_10d", False) or (float(r.get("has_stock_reg", 0) or 0) > 0)),
            "d4_blown_pm": bool(r.get("d4_blown_pm_5m", False) or r.get("d4_blown_pm_proxy", False)),
        }
        sc_res = f45.score_fixed_4to5_row(
            cand_in, open_px=float(r["B6_auc_sweet_2_7_px"]), open_pct=float(r["open_pct"]),
            is_yizi_open=not bool(r.get("buyable_open", True)),
            is_top1_4b_open=bool(int(r.get("is_top1_4b_open", 0) or 0) == 1),
            b4_rival_cnt=int(r.get("b4_rival_cnt", 1) or 1), threshold=110,
        )
        sc45_list.append(float(sc_res["score"]))
    df45_sub["audit_score"] = sc45_list
    df45_sub["net_ret_030"] = df45_sub["ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff"] - 0.003
    pre_pools["4to5"] = df45_sub[df45_sub["audit_score"] > -500].copy()

    # 3. Fangong from w2_winner_scores.parquet (rank sensitivity: Top3 vs Rank 4-6 vs Score cutoff)
    w2fg = pd.read_parquet(SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")
    fg_sub = w2fg[(~w2fg["is_live_holdout"]) & (w2fg["p_gate"] == 0) & (w2fg["in_tape17"])].copy()
    fg_sub["c6"] = fg_sub["code6"].astype(str).str.zfill(6)
    f_fg = feat["fangong"][feat["fangong"]["in_tape17"]][["t0_date", "c6", "delta_thm"]].drop_duplicates(["t0_date", "c6"])
    fg_sub = fg_sub.merge(f_fg, on=["t0_date", "c6"], how="left")
    fg_sub["audit_score"] = fg_sub["M4_PureTape_Integer"].astype(float) + fg_sub["delta_thm"].fillna(0.0)
    fg_sub["net_ret_030"] = fg_sub["ret_h5"] - 0.003
    fg_sub["rk_in_wave"] = fg_sub.groupby("t0_date")["audit_score"].rank(ascending=False, method="first")

    # Compute Scorecard for all 8 strategies
    thr_specs = {
        "3to4": (90.0, [88.0, 89.0, 90.0, 91.0, 92.0]),
        "2to3": (90.0, [88.0, 89.0, 90.0, 91.0, 92.0]),
        "high": (88.0, [86.0, 87.0, 88.0, 89.0, 90.0]),
        "20cm": (80.0, [78.0, 79.0, 80.0, 81.0, 82.0]),
        "1to2": (304.8, [299.8, 302.8, 304.8, 306.8, 309.8]),
        "pry": (165.0, [160.0, 163.0, 165.0, 167.0, 170.0]),
        "4to5": (114.0, [112.0, 113.0, 114.0, 115.0, 116.0]),
    }

    scorecard = {}
    for st in ["1to2", "2to3", "3to4", "4to5", "pry", "20cm", "high", "fangong"]:
        g_st = stand_all[stand_all["strat_key"] == st].sort_values("buy_date")
        g_sl = v25_slot[v25_slot["strat_key"] == st].sort_values("buy_date")

        dof_d = DOF_BREAKDOWN[st]
        dof_tot = sum(dof_d.values())
        n_st = len(g_st)
        n_sl = len(g_sl)
        n_elig = len(c_full["elig_pools"][st]) if st in c_full["elig_pools"] else len(fg_df)

        # Year-by-year + IS vs OOS
        by_period = {}
        periods = [
            ("ALL", "2021-11-16", "2026-11-16"),
            ("IS_21_24", "2021-11-16", "2024-12-31"),
            ("OOS_25_26", "2025-01-01", "2026-11-16"),
            ("Y2022", "2021-11-16", "2022-12-31"),
            ("Y2023", "2023-01-01", "2023-12-31"),
            ("Y2024", "2024-01-01", "2024-12-31"),
            ("Y2025", "2025-01-01", "2025-12-31"),
            ("Y2026H1", "2026-01-01", "2026-06-30"),
            ("Y2026H2_PRE", "2026-07-01", "2026-11-16"),
            ("Y2026Q4_PRE", "2026-10-01", "2026-11-16"),
        ]
        for pn, lo, hi in periods:
            r = g_st[(g_st["buy_date"] >= lo) & (g_st["buy_date"] <= hi)]["net_ret"].to_numpy(float)
            by_period[pn] = metric_pack(r)

        is_m = by_period["IS_21_24"]["mean_pct"] or 0.0
        oos_m = by_period["OOS_25_26"]["mean_pct"]
        is_sh = by_period["IS_21_24"]["sharpe_tr"] or 0.0
        oos_sh = by_period["OOS_25_26"]["sharpe_tr"]
        deg_mean = round(oos_m / is_m, 3) if (oos_m is not None and abs(is_m) > 1e-6) else None
        deg_sh = round(oos_sh / is_sh, 3) if (oos_sh is not None and abs(is_sh) > 1e-6) else None

        # Decay slope across annual buckets [Y2022..Y2026H2_PRE]
        ann_pts = []
        for idx_y, yn in enumerate(["Y2022", "Y2023", "Y2024", "Y2025", "Y2026H1", "Y2026H2_PRE"]):
            if by_period[yn]["n"] >= 1 and by_period[yn]["mean_pct"] is not None:
                ann_pts.append((idx_y, by_period[yn]["mean_pct"]))
        slope = float(np.polyfit([x[0] for x in ann_pts], [x[1] for x in ann_pts], 1)[0]) if len(ann_pts) >= 3 else None

        # Cliff sensitivity: BOTH elig_pools & pre-cutoff pools
        cliff_elig = None
        cliff_pre = None
        if st != "fangong":
            p_thr, t_list = thr_specs[st]
            ep_df = c_full["elig_pools"][st]
            sc_c = "score" if st == "4to5" else ("score_v231" if "score_v231" in ep_df.columns else "base_score")
            if st == "20cm":
                ep_df = ep_df.copy()
                ep_df["sc_tot"] = ep_df["score_v231"].astype(float) + ep_df["delta_thm"].astype(float)
                sc_c = "sc_tot"
            cliff_elig = eval_cliff_df(ep_df, sc_c, "net_ret", t_list, p_thr)
            cliff_pre = eval_cliff_df(pre_pools[st], "audit_score", "net_ret_030", t_list, p_thr)
        else:
            # Fangong rank sensitivity: top 1..3 vs 4..6 vs 7..10 + score cutoff
            fg_ranks = {}
            for rn, rlo, rhi in [("Top1_3", 1, 3), ("Rank4_6", 4, 6), ("Rank7_10", 7, 10), ("All_Gate0", 1, 999)]:
                sub_r = fg_sub[(fg_sub["rk_in_wave"] >= rlo) & (fg_sub["rk_in_wave"] <= rhi)]["net_ret_030"].to_numpy(float)
                fg_ranks[rn] = metric_pack(sub_r)
            cliff_pre = {"rank_tiers": fg_ranks, "score_cliff": eval_cliff_df(fg_sub, "audit_score", "net_ret_030", [72.0, 74.0, 76.0, 78.0, 80.0], 76.0)}

        scorecard[st] = {
            "dof": {**dof_d, "total_dof": dof_tot},
            "n_standalone": int(n_st),
            "n_slot": int(n_sl),
            "n_elig": int(n_elig),
            "n_per_dof_standalone": round(n_st / dof_tot, 2),
            "n_per_dof_slot": round(n_sl / dof_tot, 2),
            "by_period": by_period,
            "oos_is_mean_ratio": deg_mean,
            "oos_is_sharpe_ratio": deg_sh,
            "annual_slope_pp_per_step": round(slope, 2) if slope is not None else None,
            "cliff_elig": cliff_elig,
            "cliff_pre_cutoff": cliff_pre,
        }

    # Part 4: Block-Bootstrap on 10 consecutive trades from 00_V232_Base
    r_full = v25_slot.sort_values("buy_date")["net_ret"].to_numpy(float)
    r_oos = v25_slot[v25_slot["buy_date"] >= "2025-01-01"].sort_values("buy_date")["net_ret"].to_numpy(float)
    # Conservative 50% haircut on positive returns / mean shifted down by 50% of mu
    mu_oos = float(r_oos.mean())
    r_cons = r_oos - 0.50 * mu_oos  # conservative true-expectation (~+5.0%/trade instead of +10.2%)

    rng = np.random.default_rng(20261203)
    n_draws = 20000
    k_win = 10

    def run_bs(arr: np.ndarray, block_sz: int) -> dict:
        n_a = len(arr)
        draws = np.zeros((n_draws, k_win), dtype=float)
        if block_sz == 1:
            idx = rng.integers(0, n_a, size=(n_draws, k_win))
            draws = arr[idx]
        else:
            # Circular moving block bootstrap of block_sz
            n_blks = math.ceil(k_win / block_sz)
            starts = rng.integers(0, n_a, size=(n_draws, n_blks))
            for b in range(n_blks):
                for j in range(block_sz):
                    col = b * block_sz + j
                    if col < k_win:
                        draws[:, col] = arr[(starts[:, b] + j) % n_a]
        means = draws.mean(axis=1)
        wrs = (draws > 0).mean(axis=1)
        return {
            "dist_mean_pct": round(float(arr.mean() * 100.0), 2),
            "dist_wr_pct": round(float((arr > 0).mean() * 100.0), 2),
            "p_mean_le_00": round(float((means <= 0.000).mean() * 100.0), 2),
            "p_mean_le_05": round(float((means <= 0.005).mean() * 100.0), 2),
            "p_mean_le_10": round(float((means <= 0.010).mean() * 100.0), 2),
            "p_mean_le_15": round(float((means <= 0.015).mean() * 100.0), 2),
            "p_mean_le_20": round(float((means <= 0.020).mean() * 100.0), 2),
            "p_wr_le_50": round(float((wrs <= 0.500).mean() * 100.0), 2),
            "p_wr_le_40": round(float((wrs <= 0.400).mean() * 100.0), 2),
            "q05_mean_pct": round(float(np.percentile(means, 5) * 100.0), 2),
            "q10_mean_pct": round(float(np.percentile(means, 10) * 100.0), 2),
            "q50_mean_pct": round(float(np.percentile(means, 50) * 100.0), 2),
        }

    bs_res = {
        "oos_iid_10": run_bs(r_oos, 1),
        "oos_block3_10": run_bs(r_oos, 3),
        "full5y_iid_10": run_bs(r_full, 1),
        "full5y_block3_10": run_bs(r_full, 3),
        "conservative_half_expectation_iid_10": run_bs(r_cons, 1),
        "conservative_half_expectation_block3_10": run_bs(r_cons, 3),
        "actual_pre_cutoff_q4_7trades": {
            "n": int((v25_slot["buy_date"] >= "2026-10-01").sum()),
            "mean_pct": round(float(v25_slot[v25_slot["buy_date"] >= "2026-10-01"]["net_ret"].mean() * 100.0), 2),
            "wr_pct": round(float((v25_slot[v25_slot["buy_date"] >= "2026-10-01"]["net_ret"] > 0).mean() * 100.0), 2),
        },
    }

    out = {"scorecard": scorecard, "bootstrap_10trades": bs_res, "elapsed_sec": round(time.time() - t0, 2)}
    (AUDIT_DIR / "part3_overfit_x_ray.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== PART 3: 8-STRATEGY OVERFITTING X-RAY ===")
    for st, d in scorecard.items():
        all_m = d["by_period"]["ALL"]
        is_m = d["by_period"]["IS_21_24"]
        oos_m = d["by_period"]["OOS_25_26"]
        q4_m = d["by_period"]["Y2026Q4_PRE"]
        print(f"  {st:7s} | DOF={d['dof']['total_dof']:2d} | N={d['n_standalone']:3d} (slot={d['n_slot']:2d}) | "
              f"N/DOF={d['n_per_dof_standalone']:.2f} (slot={d['n_per_dof_slot']:.2f}) | "
              f"ALL={all_m['mean_pct']:+.2f}%(WR {all_m['wr_pct']:.1f}%,ex3={all_m['ex3_mean_pct']}) | "
              f"IS={is_m['mean_pct']:+.2f}%(n={is_m['n']}) -> OOS={oos_m['mean_pct'] if oos_m['mean_pct'] is not None else 'NA'}%(n={oos_m['n']}) "
              f"| OOS/IS={d['oos_is_mean_ratio']} | Q4_PRE={q4_m['mean_pct']}%(n={q4_m['n']})")
        if d["cliff_pre_cutoff"] and "cumulative" in d["cliff_pre_cutoff"]:
            c_str = " | ".join(f"{r['cutoff']}:{r['mean_pct']}%(n={r['n']})" for r in d["cliff_pre_cutoff"]["cumulative"])
            b_str = " | ".join(f"{r['bin']}:{r['mean_pct']}%(n={r['n']})" for r in d["cliff_pre_cutoff"]["bins"])
            print(f"    pre_cliff: {c_str}")
            print(f"    pre_bins : {b_str} (spearman={d['cliff_pre_cutoff']['spearman_above_low_cut']})")
        if d["cliff_elig"] and "cumulative" in d["cliff_elig"]:
            e_str = " | ".join(f"{r['cutoff']}:{r['mean_pct']}%(n={r['n']})" for r in d["cliff_elig"]["cumulative"])
            print(f"    elig_clif: {e_str} (spearman={d['cliff_elig']['spearman_above_low_cut']})")
        elif d["cliff_pre_cutoff"] and "rank_tiers" in d["cliff_pre_cutoff"]:
            rt = d["cliff_pre_cutoff"]["rank_tiers"]
            print("    fangong ranks:", {k: (v["n"], v["mean_pct"], v["wr_pct"]) for k, v in rt.items()})

    print("\n=== PART 4: 10-TRADE BLOCK-BOOTSTRAP PROBABILITIES ===")
    for k, v in bs_res.items():
        if isinstance(v, dict) and "p_mean_le_10" in v:
            print(f"  {k:40s}: base={v['dist_mean_pct']:+.2f}% | P(<=+1.0%)={v['p_mean_le_10']:.2f}% | P(<=+1.5%)={v['p_mean_le_15']:.2f}% | P(WR<=50%)={v['p_wr_le_50']:.2f}% | q05={v['q05_mean_pct']:+.2f}%")
    print(f"\n[DONE] Saved part3_overfit_x_ray.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
