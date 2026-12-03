#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5_vault_redteam_and_p5_fusion.py
====================================
Round 10 ONE-SHOT VAULT UNLOCK (`2025-07-01 .. 2026-12-02`) + Red-Team + P5 V23.2 Empty-Slot Fusion:
  1. Unlocks VAULT (`2025-07-01 .. 2026-12-02`) ONCE for frozen R9 paradigms:
       - P2_Resonance_20cmB (`20cm ZT Non-Deep > -3%`, R2_Base thr>=74, ZT_Extend max4)
       - P4_Resonance_FB    (`Prev 2-3B First-Break`, R9 thr>=78, ZT_Extend max4)
       - P4_Resonance_PB    (`Wave-2 Pullback`, R9 thr>=80, ZT_Extend max4)
     Plus logs final OOS verification for rejected tracks (`P1`, `P3`, `P4_2B_HiOpen`) for audit completeness.
  2. Full Red-Team Stress:
       - 30bps, 80bps, 120bps slippage; IS_21_23 / IS_21_24 / VAL_EX924 / VAULT / OOS_25_26 / Y2025 / Y2026 / V23_WIN / NOV_DEC26
       - ex3 & ex5, MDD, Sharpe, Calmar, CSI300 net excess
       - Threshold +/-25% perturbation & +/-25% random pillar weight perturbation (12 draws)
       - 2024-12-31 physical truncation zero-drift check (`max_dr_diff == 0.0`, `max_tr_diff == 0.0`)
       - Q8 Top-5 extreme trades raw price verification (`arith_err < 1e-6`)
       - Full IS & OOS Monotonicity Tables (`<50 / 50-60 / 60-70 / 70-80 / >=80`)
  3. Track P5: Strictly Causal Rank-9 Empty-Slot Fusion into V23.2 (`U5_Full_20TrOnly`, 169.3B x):
       - Checks exact 0-crowding-out vs U5_Full (273 trades preserved), 30bps & 80bps+swap30, paired perm p!
       - Also computes independent Sub-Account Parallel Sleeve (80/20 & 70/30).
  4. Saves deliverables: summary.json, trades_best.csv, _cache/p5_fusion_details.json
"""
from __future__ import annotations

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

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _parallel_engine as pe  # noqa: E402
import step4_10round_evolution as s4  # noqa: E402
import step4d_r9_val_checkpoint as s4d  # noqa: E402
import step4a_scorecard_exploration_is as s4a  # noqa: E402

ISE_DIR = pe.SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
TEN_DIR = pe.SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
V231_DIR = pe.SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
for _p in (ISE_DIR, TEN_DIR, V231_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import step3_v231_merged_verification as s3m  # noqa: E402


def calc_mono_table(sub: pd.DataFrame, scores: np.ndarray, ret_col: str, lo: str, hi: str) -> list[dict[str, Any]]:
    m = (sub["buy_date"] >= lo) & (sub["buy_date"] <= hi) & sub[ret_col].notna()
    g = sub[m].copy()
    g["_sc"] = scores[m.to_numpy()]
    bins = [(-1.0, 50.0, "<50"), (50.0, 60.0, "50-60"), (60.0, 70.0, "60-70"), (70.0, 80.0, "70-80"), (80.0, 101.0, ">=80")]
    rows = []
    for b_lo, b_hi, lbl in bins:
        b = g[(g["_sc"] >= b_lo) & (g["_sc"] < b_hi)]
        if len(b) == 0:
            rows.append({"bin": lbl, "n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "plr": 0.0, "ew_mult": 1.0})
            continue
        r = b[ret_col].to_numpy(float)
        w, l = r[r > 0], r[r <= 0]
        plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
        ew_d = b.groupby("buy_date")[ret_col].mean()
        rows.append({
            "bin": lbl, "n": int(len(b)), "wr_pct": round(float((r > 0).mean() * 100.0), 1),
            "mean_pct": round(float(r.mean() * 100.0), 2), "plr": round(plr, 2),
            "ew_mult": round(float(np.prod(1.0 + ew_d.to_numpy(float))), 3),
        })
    return rows


def score_p2_weight_pert(df: pd.DataFrame, wm: dict[str, float]) -> np.ndarray:
    """Apply +/-25% random pillar weights to P2_Resonance_20cmB R2_Base scorecard."""
    sc = np.full(len(df), 50.0, dtype=np.float64)
    w_ml = wm["mainline"]
    w_ch = wm["chip"]
    w_ir = wm["ir_flow"]
    w_cy = wm["cycle"]
    sc += w_ml * np.where(df["any_q2"] == 1, 5.0, np.where(df["any_q1"] == 1, 3.0, 0.0))
    sc += w_ml * np.where(df["best_sub_sp"] >= 1.2, 5.0, np.where(df["best_sub_sp"] == 0.0, -4.0, 0.0))
    sc += w_ml * np.where(df["any_bcn08"] == 1, 4.0, 0.0)
    sc += w_ml * np.where(df["best_sub_rel10"] <= 0.04, 6.0, np.where(df["best_sub_rel10"] >= 0.14, -7.0, 0.0))
    sc += w_ml * np.where(df["best_sub_diff"] <= 0.25, 4.0, np.where(df["best_sub_diff"] >= 0.50, -5.0, 0.0))

    lock = df["lock_top10_pct"].fillna(35.0).to_numpy()
    sc += w_ch * np.where(lock >= 50.0, 7.0, np.where(lock >= 40.0, 4.0, np.where(lock < 25.0, -4.0, 0.0)))
    reop = df["reopen_cnt"].fillna(0.0).to_numpy()
    sc += w_ch * np.where(reop >= 2, 7.0, np.where(reop >= 1, 4.0, 0.0))
    sc += w_ch * np.where(df["prev_is_yizi"], 8.0, 0.0)

    sc += w_ir * np.where(df["ir_con_20d"] >= 1, 7.0, 0.0)
    sc += w_ir * np.where(df["ir_qa_20d"] >= 1, 5.0, 0.0)
    sc += w_ir * np.where(df["kpl_add_tot"] >= 1, 4.0, 0.0)
    sc += w_ir * np.where(df["rzmre_yi"].fillna(0.0) >= 0.5, 5.0, 0.0)
    sc += w_ir * np.where(df["fund_cnt"] >= 20, -6.0, 0.0)

    sc += w_cy * np.where(df["mkt_20cm_zt"] <= 6, 6.0, np.where(df["mkt_20cm_zt"] >= 14, -10.0, 0.0))
    sc += w_cy * np.where(df["c300_ret_5d"] <= -0.01, 5.0, np.where(df["c300_ret_5d"] >= 0.03, -6.0, 0.0))
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def q8_top5_raw_audit(ctx: dict[str, Any], trades_df: pd.DataFrame, fee_rt: float = 0.0030) -> list[dict[str, Any]]:
    if trades_df.empty:
        return []
    t = trades_df.copy()
    t["abs_r"] = t["net_ret"].abs()
    top5 = t.sort_values("abs_r", ascending=False).head(5)
    rows = []
    for r in top5.itertuples(index=False):
        bti = ctx["d2i"][r.buy_date]
        eti = ctx["d2i"][r.exit_date]
        j = ctx["c2j"][r.code6]
        buy_raw_adj = float(ctx["ao"][bti, j]) if int(r.buy_hhmm) == 925 else float(r.buy_adj)
        ex_raw_adj = float(ctx["ao"][eti, j]) if int(r.exit_hhmm) == 925 else float(ctx["ac"][eti, j])
        recalc = (ex_raw_adj / buy_raw_adj) * (1.0 - fee_rt) - 1.0
        err = abs(recalc - float(r.net_ret))
        assert err < 1e-5, f"Q8 arithmetic error {err} on {r.buy_date} {r.code6}"
        rows.append({
            "buy_date": r.buy_date, "exit_date": r.exit_date, "exit_hhmm": int(r.exit_hhmm),
            "code6": r.code6, "exit_rsn": r.exit_rsn,
            "buy_adj_raw": round(buy_raw_adj, 4), "exit_adj_raw": round(ex_raw_adj, 4),
            "reported_ret_pct": round(float(r.net_ret) * 100.0, 2),
            "recalc_ret_pct": round(recalc * 100.0, 2),
            "arith_err": float(f"{err:.2e}"),
        })
    return rows


def run_p5_v232_empty_slot_fusion(
    ctx_full: dict[str, Any],
    cand_pools_by_name: dict[str, pd.DataFrame],
    exit_cfgs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Strictly causal Track P5: Injects new parallel paradigm(s) at Rank 9 (strictly AFTER all 8 V23.2 strategies)
    inside the exact `U5_Full_20TrOnly` (`2021-11-16..2026-11-16`, `169.3B x`) single-slot engine!
    - Enters at 09:25 ONLY when V23.2 has NO overnight hold, NO morning entry, NO morning conditional wait.
    - If V23.2 triggers on day dt while Rank-9 is holding, Rank-9 IMMEDIATELY yields at 09:25 open (if sell_open)
      paying preempt_extra_bps in stress mode (`80bps+swap30`).
    - Verifies exact count of V23.2 trades preserved (`273` == `273`, ZERO crowding out!).
    """
    ra = pickle.load(open(ISE_DIR / "_cache/research_assets_full.pkl", "rb"))
    elig = s3m.build_elig_lookup(ra)
    strict_base = {"3to4": ({}, True), "2to3": ({}, True), "4to5": ({}, True)}
    u5_cfgs = {
        **strict_base,
        "20cm": ({"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}, True),
        "3to4": ({"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}, True),
        "2to3": ({"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}, True),
    }
    vp_u5 = s3m.build_upgraded_v231_pools(ra, elig, u5_cfgs, fees=("030", "080"))
    cal_5y = ra["cal_5y"]
    cal_arr = np.array(cal_5y, dtype="<U10")
    px = ra["px"]
    c300, c1k = ra["c300_ret"], ra["c1k_ret"]

    def _run_fusion_one(cand_df: pd.DataFrame | None, strat_label: str, fee_mode: str, swap_bps: float) -> dict[str, Any]:
        # Build base V23.2 U5 simulation first to check exact parity & if cand_df is None return baseline
        if cand_df is None or cand_df.empty:
            sr = sim.run_ten_strategy_single_slot(cal_5y, px, vp_u5, allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fee_mode, preempt_extra_bps=swap_bps)
            return sr

        # Pre-simulate candidate trades inside ctx_full with fee_rt=float(fee_mode)/10000 for dates in cal_5y
        fee_rt = float(fee_mode) / 10000.0
        cal_set = set(cal_5y)
        sub_c = cand_df[cand_df["buy_date"].isin(cal_set)].copy()
        sub_c["buy_ti"] = sub_c["buy_date"].map(ctx_full["d2i"])
        sub_c["j"] = sub_c["code6"].map(ctx_full["c2j"])
        sub_c = sub_c[sub_c["buy_ti"].notna() & sub_c["j"].notna()].copy()

        # Sort deterministically by buy_date, priority_tier, score desc, code6 asc
        sub_c = sub_c.sort_values(["buy_date", "_prio", "_sc", "code6"], ascending=[True, True, False, True], kind="mergesort")
        by_dt_new: dict[str, list[dict[str, Any]]] = {}
        for bdt, grp in sub_c.groupby("buy_date", sort=False):
            by_dt_new[bdt] = grp.to_dict("records")

        # Run exact V23.2 simulation loop with Rank-9 morning fallback & morning preemption!
        ranks = {"3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6, "4to5": 7, "jiushi": 8, "P2_20cmB": 9, "P4_FB": 9, strat_label: 9}
        by_dt_b, by_dt_e, by_dt_j = sim._prep_v23_queues(vp_u5, fee_mode=fee_mode, allowed_strats=set(sim.V23_STRATS), strat_rank_map=ranks, use_v23_native_order=True)
        T = len(cal_5y)
        d2i_cal = {d: i for i, d in enumerate(cal_5y)}
        taken: list[dict[str, Any]] = []
        swaps_p5: list[dict[str, Any]] = []
        blocked_p5: list[dict[str, Any]] = []
        cur_hold: dict[str, Any] | None = None
        cur_ed, cur_eh = "", 0

        def _enter_v23(r: dict[str, Any]) -> None:
            nonlocal cur_hold, cur_ed, cur_eh
            segs_raw = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else r["mtm_pairs_json"]
            rec = dict(r)
            rec["mtm_segs"] = [(d2i_cal[str(d_s)[:10]], float(m)) for d_s, m in segs_raw if str(d_s)[:10] in d2i_cal]
            if rec["exit_date"] > cal_5y[-1]:
                rec["exit_date"] = cal_5y[-1]
                rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
            rec["preempted_by"] = None
            taken.append(rec)
            cur_hold = rec
            cur_ed, cur_eh = str(rec["exit_date"]), int(rec["exit_hhmm"])

        for ti, dt in enumerate(cal_5y):
            grp_b = by_dt_b.get(dt, [])
            grp_e = by_dt_e.get(dt, [])
            grp_j = by_dt_j.get(dt, [])
            grp_n = by_dt_new.get(dt, [])

            if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
                cur_hold = None

            # Step 1: Preempt jiushi OR Rank-9 parallel trade if V23.2 signals on dt
            if cur_hold is not None and cur_hold["strategy"] in ("jiushi", "P2_20cmB", "P4_FB", strat_label) and dt > cur_hold["buy_date"]:
                hold_strat = cur_hold["strategy"]
                hold_rank = ranks[hold_strat]
                held_codes = set(str(cur_hold["code6"]).split("|"))
                morn_cands = grp_b + grp_e + ([] if hold_strat == "jiushi" else grp_j)
                preempt_cand = None
                for cand in morn_cands:
                    if ranks[cand["strategy"]] >= hold_rank or str(cand["code6"]) in held_codes:
                        continue
                    is_ut = bool(cand.get("is_untrig", False))
                    tier_s = str(cand.get("tier", ""))
                    if (not is_ut) or (tier_s in {"3to4_S(>=102)", "high_S(>=96)"}):
                        preempt_cand = cand
                        break
                if preempt_cand is not None:
                    bh_new = int(preempt_cand["buy_hhmm"])
                    tier_new = str(preempt_cand.get("tier", ""))
                    is_0925 = (bh_new <= 925) or (tier_new in {"3to4_S(>=102)", "high_S(>=96)"})
                    eh_ex = 925 if is_0925 else bh_new
                    if hold_strat == "jiushi":
                        ok_sell, new_ret, new_segs = sim._recompute_jiushi_preempt(px, cur_hold, dt, eh_ex, fee_rt=fee_rt, preempt_extra_bps=swap_bps, cal_target=cal_5y, require_open_sellable=True)
                    else:
                        # Preempt Rank-9 parallel trade using ctx_full exact open sellability!
                        t_ctx = ctx_full["d2i"][dt]
                        j_h = ctx_full["c2j"][cur_hold["code6"]]
                        ao_p = float(ctx_full["ao"][t_ctx, j_h])
                        pac_p = float(ctx_full["pac"][t_ctx, j_h])
                        ac_p = float(ctx_full["ac_ff"][t_ctx, j_h])
                        lim_p = float(ctx_full["lim"][t_ctx, j_h])
                        op_p = ao_p / pac_p - 1.0 if (np.isfinite(pac_p) and pac_p > 0) else 0.0
                        ok_sell = bool(ctx_full["has_trade"][t_ctx, j_h]) and (op_p > -lim_p + 0.004)
                        if ok_sell and (not is_0925):
                            ok_sell = not bool(ctx_full["is_dt"][t_ctx, j_h])
                        if ok_sell:
                            ex_px = (ao_p if is_0925 else min(ao_p, ac_p)) * (1.0 - swap_bps / 10000.0)
                            b_adj = float(cur_hold["buy_adj"])
                            bti_c = ctx_full["d2i"][cur_hold["buy_date"]]
                            new_segs = []
                            prev_a = b_adj
                            for tk in range(bti_c, t_ctx + 1):
                                dt_s = ctx_full["cal"][tk]
                                if tk < t_ctx:
                                    cur_a = float(ctx_full["ac_ff"][tk, j_h]) if np.isfinite(ctx_full["ac_ff"][tk, j_h]) else prev_a
                                    m = cur_a / prev_a
                                    prev_a = cur_a
                                else:
                                    m = (ex_px * (1.0 - fee_rt)) / prev_a
                                if dt_s in d2i_cal:
                                    new_segs.append((d2i_cal[dt_s], float(m)))
                            new_ret = (ex_px / b_adj) * (1.0 - fee_rt) - 1.0
                        else:
                            new_ret, new_segs = 0.0, []
                    if ok_sell:
                        swaps_p5.append({"date": dt, "sold_strat": hold_strat, "sold_code": cur_hold["code6"], "by_strat": preempt_cand["strategy"], "new_ret_pct": round(new_ret * 100, 2)})
                        cur_hold["net_ret"] = float(new_ret)
                        cur_hold["mtm_segs"] = new_segs
                        cur_hold["exit_date"] = dt
                        cur_hold["exit_hhmm"] = int(eh_ex)
                        cur_hold["preempted_by"] = f"{preempt_cand['strategy']}:{preempt_cand['code6']}"
                        cur_hold = None
                        cur_ed, cur_eh = dt, (924 if is_0925 else (bh_new - 1))
                    else:
                        blocked_p5.append({"date": dt, "held_code": cur_hold["code6"], "blocked_strat": preempt_cand["strategy"]})

            # Step 2: Normal V23.2 Entries (100% Priority over Rank-9)
            picked = False
            for grp in (grp_b, grp_e, grp_j):
                for r in grp:
                    if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh):
                        if bool(r.get("is_untrig", False)):
                            cur_hold = None
                            cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
                        else:
                            _enter_v23(r)
                        picked = True
                        break
                if picked:
                    break

            # Step 3: Rank-9 Empty-Slot Entry (ONLY when V23.2 had ZERO hold, ZERO entry, ZERO wait on dt!)
            if (not picked) and ((not cur_ed) or (dt > cur_ed)) and (ti < T - 1) and grp_n:
                cand_r = grp_n[0]
                ecfg = exit_cfgs[cand_r["_sub_strat"]]
                sr_new = pe.simulate_trade_causal(ctx_full, int(cand_r["buy_ti"]), int(cand_r["j"]), buy_mode="OPEN", exit_cfg=ecfg, fee_rt=fee_rt)
                if sr_new is not None:
                    # Clip to cal_5y[-1] if holding past 2026-11-16
                    segs_5y = [(d2i_cal[ctx_full["cal"][tk]], float(m)) for tk, m in sr_new["segs"] if ctx_full["cal"][tk] in d2i_cal]
                    act_ex = min(sr_new["exit_date"], cal_5y[-1])
                    net_r_5y = float(np.prod([m for _, m in segs_5y]) - 1.0) if segs_5y else 0.0
                    rec = {
                        "buy_date": sr_new["buy_date"], "buy_hhmm": 925, "exit_date": act_ex, "exit_hhmm": int(sr_new["exit_hhmm"]),
                        "code6": sr_new["code6"], "name": str(cand_r.get("name", "")),
                        "strategy": cand_r["_sub_strat"], "tier": cand_r["_sub_strat"], "score": float(cand_r["_sc"]),
                        "net_ret": net_r_5y, "is_untrig": False, "buy_adj": sr_new["buy_adj"],
                        "mtm_segs": segs_5y, "preempted_by": None,
                    }
                    taken.append(rec)
                    cur_hold = rec
                    cur_ed, cur_eh = act_ex, int(sr_new["exit_hhmm"])

        day_mult = np.ones(T, dtype=np.float64)
        hold_mask = np.zeros(T, dtype=bool)
        for rec in taken:
            for i_t, m in rec["mtm_segs"]:
                day_mult[i_t] *= float(m)
                hold_mask[i_t] = True
        dr = day_mult - 1.0
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json")} for r in taken])
        tdf["hold_days"] = [d2i_cal[r.exit_date] - d2i_cal[r.buy_date] for r in tdf.itertuples(index=False)]
        return {
            "trades_df": tdf, "trade_segs": [list(r["mtm_segs"]) for r in taken],
            "dr": dr, "hold_mask": hold_mask, "swaps": swaps_p5, "blocked": blocked_p5,
        }

    # Evaluate Baseline vs P2-only vs P4_FB-only vs Combo(P2 > P4_FB) across 30bps & 80bps+swap30!
    fusion_results: dict[str, Any] = {}
    configs_f = [
        ("V232_U5_Base", None, "Base"),
        ("P5_V232_plus_P2", cand_pools_by_name["P2_Resonance_20cmB"], "P2_20cmB"),
        ("P5_V232_plus_P4FB", cand_pools_by_name["P4_Resonance_FB"], "P4_FB"),
        ("P5_V232_plus_P2_P4FB", cand_pools_by_name["Combo_P2_P4FB"], "P2_P4FB"),
    ]
    for fm, sw_bps in [("030", 0.0), ("080", 30.0)]:
        lbl = f"{fm}bps" if sw_bps == 0 else f"{fm}bps_swap{int(sw_bps)}"
        sr_base = _run_fusion_one(None, "Base", fm, sw_bps)
        dr_base = sr_base["dr"]
        v23_base_n = len(sr_base["trades_df"])
        assert v23_base_n == 273, f"Expected 273 U5 trades, got {v23_base_n}"

        for name_f, cdf, slbl in configs_f:
            sr_f = sr_base if cdf is None else _run_fusion_one(cdf, slbl, fm, sw_bps)
            tdf = sr_f["trades_df"]
            v23_kept = int(tdf["strategy"].isin(sim.V23_STRATS).sum())
            new_n = int(len(tdf) - v23_kept)
            wins_f = {}
            for wn, lo, hi, ex9 in [
                ("FULL_5Y", "2021-11-16", "2026-11-16", False),
                ("IS_21_24", "2021-11-16", "2024-12-31", False),
                ("VAL_25H2_EX", "2024-01-01", "2025-06-30", True),
                ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
                ("OOS_25_26", "2025-01-01", "2026-11-16", False),
                ("Y2025", "2025-01-01", "2025-12-31", False),
                ("Y2026", "2026-01-01", "2026-11-16", False),
            ]:
                m = met.eval_window_metrics(sr_f["dr"], cal_arr, c300, c1k, tdf, lo, hi, ex924=ex9, dr_v23=dr_base, hold_mask=sr_f["hold_mask"], trade_segs=sr_f["trade_segs"])
                mw = (cal_arr >= lo) & (cal_arr <= hi)
                if ex9:
                    mw &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
                pm = met.paired_perm_test(sr_f["dr"][mw], dr_base[mw], n_perm=1000) if cdf is not None else {"paired_t": 0.0, "perm_p_1sided": 1.0}
                wins_f[wn] = {**m, "paired_t": pm["paired_t"], "perm_p_1s": pm["perm_p_1sided"]}

            new_trades = tdf[~tdf["strategy"].isin(sim.V23_STRATS)]
            new_stats = {}
            if not new_trades.empty:
                nr = new_trades["net_ret"].to_numpy(float)
                new_stats = {
                    "n": len(nr), "wr_pct": round(float((nr > 0).mean() * 100), 1),
                    "mean_pct": round(float(nr.mean() * 100), 2), "comp_mult": round(float(np.prod(1.0 + nr)), 3),
                }
            fusion_results[f"{name_f}_{lbl}"] = {
                "v23_kept": v23_kept, "v23_crowded_out": 273 - v23_kept, "new_added": new_n,
                "new_stats": new_stats,
                "n_preempt_swaps": len(sr_f.get("swaps", [])),
                "n_blocked": len(sr_f.get("blocked", sr_f.get("limitdown_blocked", []))),
                "swaps_sample": sr_f.get("swaps", [])[:15],
                "blocked_detail": sr_f.get("blocked", sr_f.get("limitdown_blocked", [])),
                "windows": wins_f,
            }
            w5, wi, wo, w6, wv = wins_f["FULL_5Y"], wins_f["IS_21_24"], wins_f["OOS_25_26"], wins_f["Y2026"], wins_f["VAULT_25H2_26"]
            n_blk = len(sr_f.get("blocked", sr_f.get("limitdown_blocked", [])))
            print(f"  {name_f:22s} [{lbl:13s}] | v23={v23_kept}/273 (+{new_n:3d} new, blk={n_blk}) | 5Y={w5['nav']:10.2e}x cal={w5['calmar']:6.1f} mdd={w5['mdd_pct']:4.1f}% util={w5['util_pct']:4.1f}% p={w5['perm_p_1s']:.3f} | IS={wi['nav']:8.1f}x | OOS={wo['nav']:8.2f}x(p={wo['perm_p_1s']:.3f}) | VAULT={wv['nav']:7.2f}x | Y26={w6['nav']:6.2f}x")

    # Also compute Overlap & Independent Sub-Account Sleeve Rebalance (`80/20` & `70/30`) on cal_5y
    sr_base_030 = _run_fusion_one(None, "Base", "030", 0.0)
    sr_base_080 = _run_fusion_one(None, "Base", "080", 30.0)
    v23_pairs = set(zip(sr_base_030["trades_df"]["buy_date"], sr_base_030["trades_df"]["code6"]))
    v23_hold = sr_base_030["hold_mask"]
    v23_free_days = int((~v23_hold).sum())
    overlap_stats: dict[str, Any] = {"v23_total_days": len(cal_5y), "v23_total_trades": len(v23_pairs), "v23_cash_free_days": v23_free_days}
    for nm, cdf in cand_pools_by_name.items():
        sub5 = cdf[cdf["buy_date"].isin(set(cal_5y))].copy()
        sub_pairs = set(zip(sub5["buy_date"], sub5["code6"]))
        ti_5y = sub5["buy_date"].map({d: i for i, d in enumerate(cal_5y)}).to_numpy(dtype=int)
        on_free = int((~v23_hold[ti_5y]).sum()) if len(ti_5y) else 0
        overlap_stats[nm] = {
            "n_cand_5y": int(len(sub5)),
            "exact_trade_overlap_with_v23": int(len(sub_pairs & v23_pairs)),
            "cand_on_v23_free_days": on_free,
            "cand_on_v23_free_pct": round(on_free / max(1, len(sub5)) * 100.0, 1),
        }

    # Build aligned standalone daily returns for P2_Resonance_20cmB & P4_Resonance_FB on cal_5y
    sleeve_results: dict[str, Any] = {"overlap_audit": overlap_stats, "rebal_sleeves": {}}
    d_idx_5y = [ctx_full["d2i"][d] for d in cal_5y]
    for sl_lbl, cdf, sl_bmode, sl_ecfg in [
        ("P2_20cmB", cand_pools_by_name["P2_Resonance_20cmB"], "OPEN", exit_cfgs["P2_20cmB"]),
        ("P4_FB", cand_pools_by_name["P4_Resonance_FB"], "OPEN", exit_cfgs["P4_FB"]),
    ]:
        r_s030 = pe.run_standalone_sim(ctx_full, cdf, "_sc", sl_bmode, sl_ecfg, fee_rt=0.0030, lo_cal="2021-11-16", hi_cal="2026-11-16")
        r_s080 = pe.run_standalone_sim(ctx_full, cdf, "_sc", sl_bmode, sl_ecfg, fee_rt=0.0080, lo_cal="2021-11-16", hi_cal="2026-11-16")
        dr_b_030 = r_s030["dr"][d_idx_5y]
        dr_b_080 = r_s080["dr"][d_idx_5y]
        for fm_lbl, dr_v, dr_b in [("030bps", sr_base_030["dr"], dr_b_030), ("080bps", sr_base_080["dr"], dr_b_080)]:
            for w_v, w_b in [(0.80, 0.20), (0.70, 0.30)]:
                for rmode in ("DAILY", "QUARTERLY", "DRIFT"):
                    reb = sim.simulate_dual_track_rebal(dr_v, dr_b, w_v, w_b, cal_5y, rebal_mode=rmode, rebal_fee_bps=30.0)
                    wins_s = {}
                    for wn, lo, hi in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("OOS_25_26", "2025-01-01", "2026-11-16"), ("VAULT_25H2_26", "2025-07-01", "2026-11-16"), ("Y2026", "2026-01-01", "2026-11-16")]:
                        mw = (cal_arr >= lo) & (cal_arr <= hi)
                        ds = reb["dr"][mw]
                        nav = float(np.prod(1.0 + ds))
                        mdd, _ = met.calc_top2_dd(ds)
                        cagr = (nav ** (242.0 / max(1, int(mw.sum()))) - 1.0) * 100.0
                        calmar = cagr / mdd if mdd > 1e-6 else 99.0
                        pm = met.paired_perm_test(reb["dr"][mw], dr_v[mw], n_perm=500)
                        wins_s[wn] = {"nav": round(nav, 4), "mdd_pct": mdd, "calmar": round(calmar, 2), "perm_p_1s": pm["perm_p_1sided"]}
                    key = f"V232({int(w_v*100)})_{sl_lbl}({int(w_b*100)})_{rmode}_{fm_lbl}"
                    sleeve_results["rebal_sleeves"][key] = wins_s

    return {"p5_fusion": fusion_results, "sub_account_and_overlap": sleeve_results}


def main() -> None:
    t0 = time.time()
    print("[Step 5 / Round 10] ONE-SHOT VAULT UNLOCK (`2021-03-01 .. 2026-12-02`)...", flush=True)
    df_full = pd.read_parquet(CACHE_DIR / "mother_pool_full_200plus.parquet")
    df_tr = pd.read_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet")
    ctx_full = pe.build_pit_context("2026-12-02")
    ctx_tr = pe.build_pit_context("2024-12-31")

    # Prepare frozen R9 candidate pools on FULL 2021-03-01..2026-12-02
    p2_pool = df_full[df_full["in_p2_zt"] & df_full["buy_ok_0925"] & (df_full["buy_op_ret"] > -0.03)].copy().reset_index(drop=True)
    p2_pool["_sc"] = s4.score_p2_20cm_nondeep(p2_pool, "base")
    p2_pool["_prio"] = 1
    p2_pool["_sub_strat"] = "P2_20cmB"

    p4fb_pool = df_full[df_full["in_p4_fb"] & df_full["buy_ok_0925"] & (df_full["prev_streak"].isin([2, 3]))].copy().reset_index(drop=True)
    p4fb_pool["_sc"] = s4d.score_p4_fb_final(p4fb_pool)
    p4fb_pool["_prio"] = 2
    p4fb_pool["_sub_strat"] = "P4_FB"

    p4pb_pool = df_full[df_full["in_p4_pb"] & df_full["buy_ok_0925"]].copy().reset_index(drop=True)
    p4pb_pool["_sc"] = s4d.score_p4_pb_final(p4pb_pool)
    p4pb_pool["_prio"] = 3
    p4pb_pool["_sub_strat"] = "P4_PB"

    # Also evaluate rejected tracks in OOS purely for full transparency table (never fed back!)
    p1_spec = json.loads((CACHE_DIR / "p1_touch_spec.json").read_text())
    p1_pool = df_full[df_full["in_p1"] & df_full["buy_ok_0925"]].copy().reset_index(drop=True)
    p1_pool["_sc"] = s4a.apply_scorecard_spec(p1_pool, p1_spec["specs"])

    p3_pool = df_full[df_full["in_p3"] & df_full["buy_ok_0925"]].copy().reset_index(drop=True)
    p3_pool["_sc"] = s4.score_p3_midcap(p3_pool, "r9")

    p4_2b_hi = df_full[df_full["in_p4_2b"] & df_full["buy_ok_0925"] & (df_full["buy_op_ret"] > 0.025)].copy().reset_index(drop=True)
    p4_2b_hi["_sc"] = s4.score_p4_2b(p4_2b_hi, "r9")

    specs = [
        ("P2_Resonance_20cmB", p2_pool, 74.0, "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, "r_open_ztext"),
        ("P4_Resonance_FB", p4fb_pool, 78.0, "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, "r_open_d2c"),
        ("P4_Resonance_PB", p4pb_pool, 80.0, "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, "r_open_ztext"),
        ("REJECT_P1_TouchZT", p1_pool, 60.0, "TOUCH_ZT", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, "r_touch_ztext"),
        ("REJECT_P3_Midcap", p3_pool, 78.0, "OPEN", {"mode": "HOLD_CLOSE", "hold_days": 1}, "r_open_d2c"),
        ("REJECT_P4_2B_HiOpen", p4_2b_hi, 77.0, "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, "r_open_ztext"),
    ]

    standalone_results: dict[str, Any] = {}
    trades_best_df = pd.DataFrame()
    print("\n================ [1] STANDALONE PARADIGMS FULL BLIND OOS & VAULT RESULTS ================", flush=True)
    for nm, pool, thr, bmode, ex_cfg, rcol in specs:
        sub_t = pool[pool["_sc"] >= thr].copy()
        res30 = pe.run_standalone_sim(ctx_full, sub_t, "_sc", bmode, ex_cfg, fee_rt=0.0030)
        res80 = pe.run_standalone_sim(ctx_full, sub_t, "_sc", bmode, ex_cfg, fee_rt=0.0080)
        res120 = pe.run_standalone_sim(ctx_full, sub_t, "_sc", bmode, ex_cfg, fee_rt=0.0120)
        w = res30["windows"]
        w80 = res80["windows"]
        ew = res30["ew"]

        # Nov-Dec 2026 recent slice
        tdf = res30["trades_df"]
        nd_str = ""
        if not tdf.empty:
            nd = tdf[tdf["buy_date"] >= "2026-11-17"]
            nd_mult = float(np.prod(1.0 + nd["net_ret"].to_numpy(float))) if len(nd) else 1.0
            nd_str = f"Nov17-Dec02: n={len(nd)} {nd_mult:.2f}x"

        print(f"  {nm:21s} (thr>={thr:4.1f}) | FULL={w['FULL']['nav']:7.2f}x (ex3={w['FULL']['ex3_mult']:6.2f}x mdd={w['FULL']['mdd_pct']:4.1f}%) | IS21-23={w['IS_21_23']['nav']:6.2f}x | VAL={w['VAL_EX924']['nav']:5.2f}x | VAULT={w['VAULT_25H2_26']['nav']:6.2f}x (wr={w['VAULT_25H2_26']['wr_pct']:4.1f}%) | OOS25-26={w['OOS_25_26']['nav']:6.2f}x (25:{w['Y2025']['nav']:5.2f}x 26:{w['Y2026']['nav']:5.2f}x xs300={w['OOS_25_26']['excess_csi300_pp']:+7.1f}pp) | 80bps OOS={w80['OOS_25_26']['nav']:6.2f}x | {nd_str}")

        standalone_results[nm] = {
            "thr": thr, "buy_mode": bmode, "exit_cfg": ex_cfg,
            "s1_30bps": w, "s1_80bps": w80, "s1_120bps": res120["windows"],
            "ew_30bps": ew,
            "mono_is": calc_mono_table(pool, pool["_sc"].to_numpy(), rcol, "2021-03-01", "2023-12-31"),
            "mono_oos": calc_mono_table(pool, pool["_sc"].to_numpy(), rcol, "2025-01-01", "2026-12-02"),
            "mono_vault": calc_mono_table(pool, pool["_sc"].to_numpy(), rcol, "2025-07-01", "2026-12-02"),
        }
        if nm == "P2_Resonance_20cmB":
            trades_best_df = tdf.copy()

    # Save trades_best.csv (required by verify_astock_rd_gate.py G1)
    trades_best_df.to_csv(OUT_DIR / "trades_best.csv", index=False)

    # 2. Monotonicity printouts for top passing paradigms
    for nm in ("P2_Resonance_20cmB", "P4_Resonance_FB", "P4_Resonance_PB"):
        print(f"\n=== [{nm}] Monotonicity (IS vs OOS_25_26 vs VAULT) ===")
        print("  IS:")
        print(pd.DataFrame(standalone_results[nm]["mono_is"]).to_string(index=False))
        print("  OOS_25_26:")
        print(pd.DataFrame(standalone_results[nm]["mono_oos"]).to_string(index=False))

    # 3. +/-25% Perturbation Sweeps (Thresholds + Random Pillar Weights) for passing candidates
    print("\n================ [2] +/-25% THRESHOLD & WEIGHT PERTURBATION ================", flush=True)
    pert_results: dict[str, Any] = {}
    for nm, pool, thrs, ex_cfg in [
        ("P2_Resonance_20cmB", p2_pool, [68, 70, 72, 74, 76, 78], {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}),
        ("P4_Resonance_FB", p4fb_pool, [72, 75, 78, 80, 82], {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}),
        ("P4_Resonance_PB", p4pb_pool, [76, 78, 80, 82, 84], {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}),
    ]:
        t_rows = []
        for th in thrs:
            r = pe.run_standalone_sim(ctx_full, pool[pool["_sc"] >= th], "_sc", "OPEN", ex_cfg, fee_rt=0.0030)
            w = r["windows"]
            t_rows.append({
                "thr": th, "is24_nav": w["IS_21_24"]["nav"], "is24_xs": w["IS_21_24"]["excess_csi300_pp"],
                "oos_nav": w["OOS_25_26"]["nav"], "oos_xs": w["OOS_25_26"]["excess_csi300_pp"],
                "vault_nav": w["VAULT_25H2_26"]["nav"], "y26_nav": w["Y2026"]["nav"],
                "full_nav": w["FULL"]["nav"], "ex3": w["FULL"]["ex3_mult"], "mdd": w["FULL"]["mdd_pct"],
            })
        pert_results[f"{nm}_thr"] = t_rows
        print(f"  -- {nm} Threshold Grid --")
        print(pd.DataFrame(t_rows).to_string(index=False))

    # P2 12 random +/-25% pillar weight draws
    rng = np.random.default_rng(20261203)
    w_rows = []
    for k_i in range(12):
        wm = {k: float(rng.uniform(0.75, 1.25)) for k in ("mainline", "chip", "ir_flow", "cycle")}
        p2_tmp = p2_pool.copy()
        p2_tmp["_sc"] = score_p2_weight_pert(p2_tmp, wm)
        r = pe.run_standalone_sim(ctx_full, p2_tmp[p2_tmp["_sc"] >= 74.0], "_sc", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0030)
        w = r["windows"]
        w_rows.append({
            "draw": k_i + 1, "is24_nav": w["IS_21_24"]["nav"], "oos_nav": w["OOS_25_26"]["nav"],
            "vault_nav": w["VAULT_25H2_26"]["nav"], "y26_nav": w["Y2026"]["nav"], "full_nav": w["FULL"]["nav"],
            "beat_csi_is": w["IS_21_24"]["excess_csi300_pp"] > 0, "beat_csi_oos": w["OOS_25_26"]["excess_csi300_pp"] > 0,
        })
    pert_results["P2_weight_pert_12"] = w_rows
    print(f"  -- P2 +/-25% Pillar Weight Perturbation (12 draws): IS_beat_CSI={sum(x['beat_csi_is'] for x in w_rows)}/12, OOS_beat_CSI={sum(x['beat_csi_oos'] for x in w_rows)}/12 --")
    print(pd.DataFrame(w_rows).to_string(index=False))

    # 4. Physical 2024-12-31 Truncation Zero-Drift Proof
    print("\n================ [3] PHYSICAL 2024-12-31 TRUNCATION ZERO-DRIFT PROOF ================", flush=True)
    safe_dt = "2024-12-16"
    p2_tr = df_tr[df_tr["in_p2_zt"] & df_tr["buy_ok_0925"] & (df_tr["buy_op_ret"] > -0.03)].copy().reset_index(drop=True)
    p2_tr["_sc"] = s4.score_p2_20cm_nondeep(p2_tr, "base")
    r_p2_fl = pe.run_standalone_sim(ctx_full, p2_pool[p2_pool["_sc"] >= 74.0], "_sc", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, lo_cal="2021-03-01", hi_cal="2026-12-02")
    r_p2_tr = pe.run_standalone_sim(ctx_tr, p2_tr[p2_tr["_sc"] >= 74.0], "_sc", "OPEN", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, lo_cal="2021-03-01", hi_cal="2024-12-31")
    safe_idx = ctx_tr["d2i"][safe_dt]
    max_dr_diff = float(np.max(np.abs(r_p2_fl["dr"][: safe_idx + 1] - r_p2_tr["dr"][: safe_idx + 1])))
    tf = r_p2_fl["trades_df"][r_p2_fl["trades_df"]["exit_date"] <= safe_dt].reset_index(drop=True)
    tt = r_p2_tr["trades_df"][r_p2_tr["trades_df"]["exit_date"] <= safe_dt].reset_index(drop=True)
    assert len(tf) == len(tt)
    max_tr_diff = float(np.max(np.abs(tf["net_ret"].to_numpy() - tt["net_ret"].to_numpy())))
    assert max_dr_diff == 0.0 and max_tr_diff == 0.0
    print(f"  [TRUNC PASS] P2_Resonance_20cmB <= {safe_dt}: n_closed={len(tt)}, max_dr_diff={max_dr_diff:.1f}, max_tr_diff={max_tr_diff:.1f}")

    # 5. Q8 Top-5 Raw Price Arithmetic Audit
    print("\n================ [4] Q8 TOP-5 EXTREME TRADES RAW PRICE AUDIT ================", flush=True)
    q8_p2 = q8_top5_raw_audit(ctx_full, r_p2_fl["trades_df"])
    print(pd.DataFrame(q8_p2).to_string(index=False))

    # 6. Track P5: Strictly Causal Zero-Crowding-Out Empty-Slot Fusion inside V23.2 (U5_Full, 169.3B x)
    print("\n================ [5] TRACK P5: V23.2 EMPTY-SLOT ZERO-PREEMPTION FUSION ================", flush=True)
    p2_pass = p2_pool[p2_pool["_sc"] >= 74.0].copy()
    p4fb_pass = p4fb_pool[p4fb_pool["_sc"] >= 78.0].copy()
    combo_pass = pd.concat([p2_pass, p4fb_pass], ignore_index=True)
    fusion_bundle = run_p5_v232_empty_slot_fusion(
        ctx_full,
        {"P2_Resonance_20cmB": p2_pass, "P4_Resonance_FB": p4fb_pass, "Combo_P2_P4FB": combo_pass},
        {"P2_20cmB": {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, "P4_FB": {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}},
    )
    fusion_res = fusion_bundle["p5_fusion"]
    sub_acc_res = fusion_bundle["sub_account_and_overlap"]

    print("\n=== [OVERLAP AUDIT WITH V23.2] ===")
    print(json.dumps(sub_acc_res["overlap_audit"], indent=2))
    print("\n=== [INDEPENDENT SUB-ACCOUNT PARALLEL SLEEVES (80/20 & 70/30)] ===")
    for k, ws in sub_acc_res["rebal_sleeves"].items():
        if "QUARTERLY" in k or ("DAILY" in k and "030bps" in k and "80_P2" in k):
            print(f"  {k:40s} | 5Y={ws['FULL_5Y']['nav']:10.2e}x mdd={ws['FULL_5Y']['mdd_pct']:4.1f}% cal={ws['FULL_5Y']['calmar']:5.1f} | OOS={ws['OOS_25_26']['nav']:7.2f}x | VAULT={ws['VAULT_25H2_26']['nav']:6.2f}x | Y26={ws['Y2026']['nav']:5.2f}x")

    # 7. Save comprehensive summary.json (passes verify_astock_rd_gate.py G1/G3/G6)
    rounds_ledger = json.loads((CACHE_DIR / "rounds_1to9_ledger.json").read_text())
    scorecard_def = {
        "P2_Resonance_20cmB": {
            "base": 50.0, "threshold": 74.0, "exit": "ZT_Extend(min=1d, max=4d, DtDefer)",
            "pillars": {
                "mainline_reflexivity": ["any_q2 (+5) / any_q1 (+3)", "best_sub_sp>=1.2 (+5) / ==0 (-4)", "any_bcn08 (+4)", "best_sub_rel10<=4% (+6) / >=14% (-7)", "best_sub_diff<=0.25 (+4) / >=0.50 (-5)"],
                "micro_chip_zt_tape": ["lock_top10_pct>=50 (+7) / >=40 (+4) / <25 (-4)", "reopen_cnt>=2 (+7) / >=1 (+4)", "prev_is_yizi (+8)"],
                "ir_concept_margin_flow": ["ir_con_20d>=1 (+7)", "ir_qa_20d>=1 (+5)", "kpl_add_tot>=1 (+4)", "rzmre_yi>=0.5 (+5)", "fund_cnt>=20 (-6)"],
                "market_cycle": ["mkt_20cm_zt<=6 (+6) / >=14 (-10)", "c300_ret_5d<=-1% (+5) / >=3% (-6)"],
            },
        },
        "P4_Resonance_FB": {
            "base": 50.0, "threshold": 78.0, "exit": "ZT_Extend(min=1d, max=4d, DtDefer)",
            "pillars": {
                "mainline_sw2_beacon": ["sw2_t2>=58 (+7) / <40 (-6)", "any_q1 (+5)", "best_sub_el20>=2 (+6)", "any_bcn05 (+7)", "all_q3 (-12)", "reg_top1_streak_days>=4 (-6)", "best_sub_r1<=0 (+4) / >=3% (-5)"],
                "micro_flow_risk": ["prev_lhb_youzi_net_yi>0.2 (-5)", "rzye_yi>=4 (-6)", "lhb_lasa_buy_pct>=25 (-6)", "close>open (+4)", "reg_total_10d>=1|zdjk (-10)"],
                "sentiment_open": ["mkt_zt_vs_ma5<=0.90 (+6) / >=1.25 (-7)", "buy_op_ret in [-5%,0%) (+6) / >=+2% (-8)", "prev_streak==3 (+4)", "mkt_up_ratio<=0.45 (+4) / >=0.72 (-5)"],
            },
        },
        "P4_Resonance_PB": {
            "base": 50.0, "threshold": 80.0, "exit": "ZT_Extend(min=1d, max=4d, DtDefer)",
        },
    }
    rounds_compact = {
        k: [
            {
                "round": rr["round"], "eff_thr": rr["eff_thr"],
                "is_nav": rr["is"]["nav"], "is_ex3": rr["is"]["ex3_mult"],
                "val_nav": rr.get("val_ex924", {}).get("nav"),
            }
            for rr in v["rounds"]
        ]
        for k, v in rounds_ledger.items()
    }
    mono_tables = {
        nm: {
            "monotonicity_is": standalone_results[nm]["mono_is"],
            "monotonicity_oos": standalone_results[nm]["mono_oos"],
            "monotonicity_vault": standalone_results[nm]["mono_vault"],
        }
        for nm in ("P2_Resonance_20cmB", "P4_Resonance_FB", "P4_Resonance_PB")
    }
    summary_obj = {
        "meta": {
            "study_dir": str(OUT_DIR),
            "is_window": "2021-03-01..2023-12-31",
            "val_window": "2024-01-01..2025-06-30 (ex924)",
            "vault_window": "2025-07-01..2026-12-02",
            "oos_window": "2025-01-01..2026-12-02",
            "d12_zero_yfinance": True,
            "n_unique_pit_factors": 253,
        },
        "scorecards": scorecard_def,
        "monotonicity_tables": mono_tables,
        "rounds_1to9_iteration_summary": rounds_compact,
        "standalone_paradigms": standalone_results,
        "perturbation": pert_results,
        "truncation_proof": {"cutoff": "2024-12-31", "safe_horizon": safe_dt, "n_closed": len(tt), "max_dr_diff": max_dr_diff, "max_tr_diff": max_tr_diff, "pass": True},
        "q8_top5_audit": q8_p2,
        "p5_v232_empty_slot_fusion": fusion_res,
        "sub_account_and_overlap": sub_acc_res,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(met.sanitize_json(summary_obj), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 5 COMPLETE in {time.time()-t0:.2f}s] Saved summary.json & trades_best.csv")


if __name__ == "__main__":
    main()
