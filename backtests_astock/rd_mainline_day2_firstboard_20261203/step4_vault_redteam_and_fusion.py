#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_vault_redteam_and_fusion.py
=================================
Round 10 ONE-SHOT VAULT UNLOCK (`2025-07-01 .. 2026-12-02`) + Complete Step 6 & Step 7:
  1. Unlocks VAULT ONCE for frozen Round 9 tracks:
       - Track A: `10CM_HIT_ZT` (R4 continuous scorecard, thr>=77.0, ZT_EXTEND max4, S1 & S2 & EW)
       - Track B: `20CM_HIT_ZT` (R7 continuous scorecard, thr>=74.0, ZT_EXTEND max4, S1 & S2 & EW)
  2. Full Slippage Matrix (30bps, 50bps, 80bps, 120bps) & Full D15 Windows + Modern 3-Period (FULL / LAST_3Y / RECENT_1Y).
  3. Full Monotonicity Tables (`<50 / 50-60 / 60-70 / 70-80 / 80-90 / >=90` and 5-bin) in IS, VAL, VAULT, OOS.
  4. Threshold Grid & +/-20% Random Pillar Weight Perturbations (12 draws).
  5. Physical 2024-12-31 Truncation Zero-Drift Proof (`max_dr_diff == 0.0`, `max_tr_diff == 0.0`).
  6. Q8 Top-5 Extreme Trades Raw Price Arithmetic Audit (`arith_err < 1e-5`).
  7. Auxiliary `auction.db` 53-day diagnostic (`2026-09-08..2026-11-23`) on VAULT candidates.
  8. Exact V23.2 (`169.3B x`) overlap & zero-crowding-out Rank-9 Empty-Slot Fusion + Sub-Account Parallel Sleeves (80/20 & 70/30).
  9. Outputs `summary.json` & `trades_best.csv` passing `verify_astock_rd_gate.py`.
"""
from __future__ import annotations

import json
import math
import pickle
import sqlite3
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

import _engine as eng  # noqa: E402
import step3b_r4_to_r6_and_val as s3b  # noqa: E402
import step3c_r7_to_r9_and_val as s3c  # noqa: E402

ISE_DIR = eng.SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
TEN_DIR = eng.SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
V231_DIR = eng.SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
for _p in (ISE_DIR, TEN_DIR, V231_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import step3_v231_merged_verification as s3m  # noqa: E402


def plin(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.interp(np.nan_to_num(x.astype(np.float64), nan=xp[len(xp) // 2]), xp, fp)


def score_10cm_pert(df: pd.DataFrame, wm: dict[str, float]) -> np.ndarray:
    """Apply +/-20% random pillar weights to frozen 10CM_HIT_ZT R4 scorecard."""
    sc = np.full(len(df), 50.0, dtype=np.float64)
    p1 = (
        plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-4.0, 3.0, 7.0, 10.0])
        + np.where(df["any_q1"] == 1, 3.5, np.where(df["any_q2"] == 1, 2.5, 0.0))
        + np.where(df["any_bcn08"] == 1, 6.5, np.where(df["any_bcn05"] == 1, 4.0, 0.0))
        + plin(df["best_sub_bcn08_net"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [0.0, 2.5, 4.5, 6.0])
        + plin(df["best_sub_rk_rot"].to_numpy(), [1.0, 5.0, 15.0, 35.0], [4.5, 2.5, 0.0, -3.0])
        + plin(df["ih_inst_minus_retail"].to_numpy(), [-1.5, 0.0, 1.0, 2.5], [-2.5, 0.0, 2.5, 4.0])
    )
    p2 = (
        plin(df["t_pion_hiop_0925"].to_numpy(), [0.0, 2.0, 5.0, 10.0], [2.5, 0.0, -4.5, -8.0])
        + plin(df["ix_pion_yizi_ratio"].to_numpy(), [0.0, 0.25, 0.6, 1.0], [2.5, 0.0, -4.0, -7.0])
        + plin(df["t_pion_max_streak_t1"].to_numpy(), [0.0, 2.0, 4.0, 7.0], [2.5, 0.5, -2.5, -5.0])
    )
    p3 = (
        plin(df["dist_ma5"].to_numpy(), [-0.06, -0.01, 0.03, 0.09], [6.0, 3.5, -2.5, -8.0])
        + plin(df["pos_20d_box"].to_numpy(), [0.15, 0.50, 0.80, 1.0], [5.5, 2.5, -3.5, -7.5])
        + plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.05, 0.15], [-4.5, 0.0, 3.5, 6.5])
        + plin(df["ret"].to_numpy(), [-0.04, 0.0, 0.025, 0.06], [2.5, 1.5, -2.0, -5.0])
        + plin(df["clv"].to_numpy(), [-0.8, 0.0, 0.6, 1.0], [1.5, 0.5, -1.5, -3.0])
    )
    p4 = (
        plin(df["buy_op_ret"].to_numpy(), [-0.06, -0.015, 0.015, 0.045, 0.08], [-4.0, 2.0, 4.5, 1.0, -4.5])
        + np.where(df["t_is_friday"] == 1, 5.5, 0.0)
    )
    p5 = (
        plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 10.0, 25.0, 45.0], [0.0, -2.0, -8.0, -14.0])
        + plin(df["lhb_lasa_5d_max"].to_numpy(), [0.0, 15.0, 30.0, 50.0], [0.0, -1.5, -4.5, -8.0])
        + plin(df["ths_cap_inflow_yi"].to_numpy(), [-0.5, 0.0, 0.3, 1.2], [0.0, 0.0, -2.5, -6.0])
        + np.where(df["broker_up_30d"] >= 1, -3.5, 0.0)
        + np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
        + np.where(df["best_sub_brk"] == 1, -3.5, 0.0)
        + np.where(df["close"] < 3.0, -4.0, 0.0)
    )
    sc += wm["p1"] * p1 + wm["p2"] * p2 + wm["p3"] * p3 + wm["p4"] * p4 + wm["p5"] * p5
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def score_20cm_pert(df: pd.DataFrame, wm: dict[str, float]) -> np.ndarray:
    """Apply +/-20% random pillar weights to frozen 20CM_HIT_ZT R7 scorecard."""
    sc = np.full(len(df), 50.0, dtype=np.float64)
    p1 = (
        plin(df["best_sub_bcn08_net"].to_numpy(), [0.0, 0.8, 2.0, 5.0], [-2.0, 5.0, 8.0, 10.5])
        + np.where(df["any_bcn08"] == 1, 5.0, np.where(df["any_bcn05"] == 1, 2.5, -2.0))
        + plin(df["best_sub_t4_nb"].to_numpy(), [45.0, 60.0, 75.0, 90.0], [-3.0, 2.0, 4.5, 6.5])
        + plin(df["reg_leader_turnover_20d"].to_numpy(), [0.2, 0.5, 0.8], [-2.0, 2.0, 5.0])
        + plin(df["ml_t4_1d_chg"].to_numpy(), [-15.0, 0.0, 12.0, 30.0], [3.0, 1.5, -3.0, -6.5])
    )
    p2 = (
        plin(df["dist_ma5"].to_numpy(), [-0.05, 0.01, 0.06, 0.14], [4.5, 2.5, -3.5, -8.0])
        + plin(df["pos_20d_box"].to_numpy(), [0.15, 0.55, 0.82, 1.0], [4.5, 2.5, -4.0, -8.5])
        + plin(df["ix_rel_lag_5d"].to_numpy(), [-0.10, 0.0, 0.06, 0.16], [-4.0, 0.0, 4.0, 6.5])
        + plin(df["ret"].to_numpy(), [-0.10, -0.025, 0.0, 0.025, 0.08], [-9.0, 0.5, 3.0, 0.0, -6.0])
        + plin(df["amt_ratio_20d"].to_numpy(), [0.5, 1.1, 2.0, 3.5], [2.5, 1.0, -3.0, -6.0])
    )
    p3 = (
        plin(df["buy_op_ret"].to_numpy(), [-0.06, -0.005, 0.012, 0.055, 0.10], [-6.0, -1.0, 4.5, 5.5, -3.5])
        + plin(df["t_sub_op_rank_pct"].to_numpy(), [0.0, 0.45, 0.72, 1.0], [-3.0, 0.0, 3.5, 4.5])
        + plin(df["t_pion_yizi_0925"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [2.0, 0.0, -4.0, -7.5])
        + plin(df["real_free_mcap_yi"].fillna(80.0).to_numpy(), [5.0, 15.0, 45.0, 120.0, 350.0], [0.5, 3.5, 1.5, -3.5, -8.5])
        + plin(df["lock_top10_pct"].fillna(35.0).to_numpy(), [15.0, 35.0, 50.0], [-1.5, 0.5, 2.5])
        + np.where(df["t_is_friday"] == 1, 4.5, 0.0)
    )
    p4 = (
        np.where((df["listed_days"] < 60) | df["real_free_mcap_yi"].isna(), -6.5, 0.0)
        + plin(df["zt_cnt_120d"].to_numpy(), [0.0, 1.0, 3.0, 6.0], [2.0, 0.0, -3.5, -6.5])
        + plin(df["lhb_youzi_3d_sum"].to_numpy(), [-0.5, 0.0, 0.5, 1.5], [1.0, 0.0, -4.5, -8.5])
        + plin(df["lhb_lasa_buy_pct"].to_numpy(), [0.0, 12.0, 25.0, 40.0], [0.0, -2.0, -7.0, -12.0])
        + plin(df["best_sub_reg5"].to_numpy(), [0.0, 1.0, 3.0], [1.0, -4.5, -9.0])
        + np.where((df["reg_total_10d"] >= 1) | df["zdjk_active"], -12.0, 0.0)
    )
    sc += wm["p1"] * p1 + wm["p2"] * p2 + wm["p3"] * p3 + wm["p4"] * p4
    return np.clip(np.round(sc, 2), 0.0, 100.0)


def calc_mono_6bin(sub: pd.DataFrame, scol: str, lo: str, hi: str, fee_rt: float = 0.0080, ex924: bool = False) -> list[dict[str, Any]]:
    m = (sub["buy_date"] >= lo) & (sub["buy_date"] <= hi) & sub["r_touch_ztext"].notna()
    if ex924:
        m &= ~((sub["buy_date"] >= "2024-09-24") & (sub["buy_date"] <= "2024-10-10"))
    g = sub[m].copy()
    sc = g[scol].to_numpy(float)
    r = g["r_touch_ztext"].to_numpy(float) - (fee_rt - 0.0030)
    bins = [(-1, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 101, ">=90")]
    out = []
    for blo, bhi, lbl in bins:
        bm = (sc >= blo) & (sc < bhi)
        if not bm.any():
            out.append({"bin": lbl, "n": 0, "seal_pct": 0.0, "wr_pct": 0.0, "mean_pct": 0.0, "plr": 0.0})
            continue
        rb = r[bm]
        w, l = rb[rb > 0], rb[rb <= 0]
        plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else 0.0
        out.append({
            "bin": lbl, "n": int(bm.sum()),
            "seal_pct": round(float(g.loc[bm, "buy_is_zt"].mean() * 100.0), 1),
            "wr_pct": round(float((rb > 0).mean() * 100.0), 1),
            "mean_pct": round(float(rb.mean() * 100.0), 2),
            "plr": round(plr, 2),
        })
    return out


def eval_3periods(ctx: dict[str, Any], dr: np.ndarray, tdf: pd.DataFrame, segs: list, slot_mult: np.ndarray | None, trade_slots: list[int] | None) -> dict[str, Any]:
    cal_arr = np.array(ctx["cal"], dtype="<U10")
    out = {}
    for wn, lo, hi in [
        ("FULL", "2021-03-01", "2026-12-02"),
        ("LAST_3Y", "2023-12-04", "2026-12-02"),
        ("RECENT_1Y", "2025-12-03", "2026-12-02"),
        ("IS_21_23", "2021-03-01", "2023-12-31"),
        ("VAL_EX924", "2024-01-01", "2025-06-30"),
        ("VAULT_25H2_26", "2025-07-01", "2026-12-02"),
        ("OOS_25_26", "2025-01-01", "2026-12-02"),
        ("Y2025", "2025-01-01", "2025-12-31"),
        ("Y2026", "2026-01-01", "2026-12-02"),
    ]:
        out[wn] = eng.eval_window_metrics_fast(dr, cal_arr, ctx["c300_ret"], tdf, segs, lo, hi, ex924=(wn == "VAL_EX924"), slot_mult=slot_mult, trade_slots=trade_slots)
    return out


def q8_top5_raw_audit(ctx: dict[str, Any], tdf: pd.DataFrame, fee_rt: float = 0.0080) -> list[dict[str, Any]]:
    if tdf.empty:
        return []
    t = tdf.copy()
    t["abs_r"] = t["net_ret"].abs()
    top5 = t.sort_values("abs_r", ascending=False).head(5)
    rows = []
    for r in top5.itertuples(index=False):
        bti = ctx["d2i"][r.buy_date]
        eti = ctx["d2i"][r.exit_date]
        j = ctx["c2j"][r.code6]
        pre_r = float(ctx["pre_raw"][bti, j])
        lim_b = float(ctx["lim"][bti, j])
        zt_raw = round(pre_r * (1.0 + lim_b) + 1e-9, 2)
        buy_raw_adj = zt_raw / float(ctx["qfq"][bti, j])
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


def run_v232_rank9_hitz_fusion(ctx_full: dict[str, Any], cand_dict: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """
    Strictly causal Rank-9 Empty-Slot Fusion into V23.2 (`U5_Full`, 169.3B x, 2021-11-16..2026-11-16).
    For HIT_ZT candidates (`buy_hhmm=1000`), injects ONLY on days where V23.2 has NO hold, NO morning entry, NO morning wait.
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
    d2i_cal = {d: i for i, d in enumerate(cal_5y)}
    T = len(cal_5y)

    def _run_one(cand_df: pd.DataFrame | None, fee_mode: str, swap_bps: float, order_mode: str = "score") -> dict[str, Any]:
        if cand_df is None or cand_df.empty:
            return sim.run_ten_strategy_single_slot(cal_5y, px, vp_u5, allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fee_mode, preempt_extra_bps=swap_bps)

        fee_rt = float(fee_mode) / 10000.0
        cal_set = set(cal_5y)
        sub_c = cand_df[cand_df["buy_date"].isin(cal_set)].copy()
        sub_c["buy_ti"] = sub_c["buy_date"].map(ctx_full["d2i"])
        sub_c["j"] = sub_c["code6"].map(ctx_full["c2j"])
        sub_c["rank_sc"] = sub_c["_sc"].astype(float)
        sub_c["sub_strat"] = sub_c["_sub_strat"].astype(str)
        sub_c = sub_c[sub_c["buy_ti"].notna() & sub_c["j"].notna()].copy()

        # Pre-simulate TOUCH_ZT causal outcomes
        by_dt_new: dict[str, list[dict[str, Any]]] = {}
        ecfg = {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}
        for row in sub_c.itertuples(index=False):
            sr = eng.simulate_trade_causal(ctx_full, int(row.buy_ti), int(row.j), buy_mode="TOUCH_ZT", exit_cfg=ecfg, fee_rt=fee_rt)
            if sr is not None:
                sr["_sc"] = float(row.rank_sc)
                sr["_sub_strat"] = str(row.sub_strat)
                sr["name"] = str(row.name)
                by_dt_new.setdefault(sr["buy_date"], []).append(sr)
        for dt_k, lst in by_dt_new.items():
            if order_mode == "worst":
                lst.sort(key=lambda x: (x["net_ret"], x["code6"]))
            else:
                lst.sort(key=lambda x: (-x["_sc"], x["code6"]))

        ranks = {"3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6, "4to5": 7, "jiushi": 8, "D2_10cm_HZ": 9, "D2_20cm_HZ": 9}
        by_dt_b, by_dt_e, by_dt_j = sim._prep_v23_queues(vp_u5, fee_mode=fee_mode, allowed_strats=set(sim.V23_STRATS), strat_rank_map=ranks, use_v23_native_order=True)
        taken: list[dict[str, Any]] = []
        swaps_new: list[dict[str, Any]] = []
        blocked_new: list[dict[str, Any]] = []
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
            grp_b = by_dt_b.get(dt, []); grp_e = by_dt_e.get(dt, []); grp_j = by_dt_j.get(dt, []); grp_n = by_dt_new.get(dt, [])
            if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
                cur_hold = None

            if cur_hold is not None and cur_hold["strategy"] in ("jiushi", "D2_10cm_HZ", "D2_20cm_HZ") and dt > cur_hold["buy_date"]:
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
                        t_ctx = ctx_full["d2i"][dt]
                        j_h = ctx_full["c2j"][cur_hold["code6"]]
                        ao_p = float(ctx_full["ao"][t_ctx, j_h]); pac_p = float(ctx_full["pac"][t_ctx, j_h])
                        ac_p = float(ctx_full["ac_ff"][t_ctx, j_h]); lim_p = float(ctx_full["lim"][t_ctx, j_h])
                        op_p = ao_p / pac_p - 1.0 if (np.isfinite(pac_p) and pac_p > 0) else 0.0
                        ok_sell = bool(ctx_full["has_trade"][t_ctx, j_h]) and (op_p > -lim_p + 0.004)
                        if ok_sell and (not is_0925):
                            ok_sell = not bool(ctx_full["is_dt"][t_ctx, j_h])
                        if ok_sell:
                            ex_px = (ao_p if is_0925 else min(ao_p, ac_p)) * (1.0 - swap_bps / 10000.0)
                            b_adj = float(cur_hold["buy_adj"]); bti_c = ctx_full["d2i"][cur_hold["buy_date"]]
                            new_segs = []; prev_a = b_adj
                            for tk in range(bti_c, t_ctx + 1):
                                dt_s = ctx_full["cal"][tk]
                                if tk < t_ctx:
                                    cur_a = float(ctx_full["ac_ff"][tk, j_h]) if np.isfinite(ctx_full["ac_ff"][tk, j_h]) else prev_a
                                    m = cur_a / prev_a; prev_a = cur_a
                                else:
                                    m = (ex_px * (1.0 - fee_rt)) / prev_a
                                if dt_s in d2i_cal:
                                    new_segs.append((d2i_cal[dt_s], float(m)))
                            new_ret = (ex_px / b_adj) * (1.0 - fee_rt) - 1.0
                        else:
                            new_ret, new_segs = 0.0, []
                    if ok_sell:
                        swaps_new.append({"date": dt, "sold_strat": hold_strat, "sold_code": cur_hold["code6"], "by_strat": preempt_cand["strategy"], "new_ret_pct": round(new_ret * 100, 2)})
                        cur_hold["net_ret"] = float(new_ret); cur_hold["mtm_segs"] = new_segs
                        cur_hold["exit_date"] = dt; cur_hold["exit_hhmm"] = int(eh_ex)
                        cur_hold["preempted_by"] = f"{preempt_cand['strategy']}:{preempt_cand['code6']}"
                        cur_hold = None; cur_ed, cur_eh = dt, (924 if is_0925 else (bh_new - 1))
                    else:
                        blocked_new.append({"date": dt, "held_code": cur_hold["code6"], "blocked_strat": preempt_cand["strategy"]})

            picked = False
            for grp in (grp_b, grp_e, grp_j):
                for r in grp:
                    if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh):
                        if bool(r.get("is_untrig", False)):
                            cur_hold = None; cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
                        else:
                            _enter_v23(r)
                        picked = True; break
                if picked: break

            # Rank-9 Empty-Slot Entry (ONLY when V23.2 had ZERO hold, ZERO entry, ZERO wait on dt!)
            if (not picked) and ((not cur_ed) or (dt > cur_ed)) and (ti < T - 1) and grp_n:
                sr_new = grp_n[0]
                segs_5y = [(d2i_cal[ctx_full["cal"][tk]], float(m)) for tk, m in sr_new["segs"] if ctx_full["cal"][tk] in d2i_cal]
                act_ex = min(sr_new["exit_date"], cal_5y[-1])
                net_r_5y = float(np.prod([m for _, m in segs_5y]) - 1.0) if segs_5y else 0.0
                rec = {
                    "buy_date": sr_new["buy_date"], "buy_hhmm": 1000, "exit_date": act_ex, "exit_hhmm": int(sr_new["exit_hhmm"]),
                    "code6": sr_new["code6"], "name": sr_new["name"],
                    "strategy": sr_new["_sub_strat"], "tier": sr_new["_sub_strat"], "score": sr_new["_sc"],
                    "net_ret": net_r_5y, "is_untrig": False, "buy_adj": sr_new["buy_adj"],
                    "mtm_segs": segs_5y, "preempted_by": None,
                }
                taken.append(rec); cur_hold = rec; cur_ed, cur_eh = act_ex, int(sr_new["exit_hhmm"])

        day_mult = np.ones(T, dtype=np.float64); hold_mask = np.zeros(T, dtype=bool)
        for rec in taken:
            for i_t, m in rec["mtm_segs"]:
                day_mult[i_t] *= float(m); hold_mask[i_t] = True
        dr = day_mult - 1.0
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json")} for r in taken])
        tdf["hold_days"] = [d2i_cal[r.exit_date] - d2i_cal[r.buy_date] for r in tdf.itertuples(index=False)]
        return {"trades_df": tdf, "trade_segs": [list(r["mtm_segs"]) for r in taken], "dr": dr, "hold_mask": hold_mask, "swaps": swaps_new, "blocked": blocked_new}

    fusion_res = {}
    for fm, sw_bps in [("030", 0.0), ("080", 30.0)]:
        lbl = f"{fm}bps" if sw_bps == 0 else f"{fm}bps_swap{int(sw_bps)}"
        sr_base = _run_one(None, fm, sw_bps)
        dr_base = sr_base["dr"]
        assert len(sr_base["trades_df"]) == 273
        for nm, cdf in [
            ("V232_Base", None),
            ("Fusion_10CM", cand_dict["10CM_HIT_ZT"]),
            ("Fusion_20CM", cand_dict["20CM_HIT_ZT"]),
            ("Fusion_Both", pd.concat([cand_dict["20CM_HIT_ZT"], cand_dict["10CM_HIT_ZT"]], ignore_index=True)),
        ]:
            for omode in (["score", "worst"] if cdf is not None else ["score"]):
                key = f"{nm}_{lbl}" if omode == "score" else f"{nm}_{lbl}_worst"
                sr_f = sr_base if cdf is None else _run_one(cdf, fm, sw_bps, order_mode=omode)
                tdf = sr_f["trades_df"]
                v23_kept = int(tdf["strategy"].isin(sim.V23_STRATS).sum())
                new_n = int(len(tdf) - v23_kept)
                wins_f = {}
                for wn, lo, hi, ex9 in [
                    ("FULL_5Y", "2021-11-16", "2026-11-16", False), ("IS_21_24", "2021-11-16", "2024-12-31", False),
                    ("VAL_EX924", "2024-01-01", "2025-06-30", True), ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
                    ("OOS_25_26", "2025-01-01", "2026-11-16", False), ("Y2025", "2025-01-01", "2025-12-31", False), ("Y2026", "2026-01-01", "2026-11-16", False),
                ]:
                    m = met.eval_window_metrics(sr_f["dr"], cal_arr, c300, c1k, tdf, lo, hi, ex924=ex9, dr_v23=dr_base, hold_mask=sr_f["hold_mask"], trade_segs=sr_f["trade_segs"])
                    mw = (cal_arr >= lo) & (cal_arr <= hi)
                    if ex9: mw &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
                    pm = met.paired_perm_test(sr_f["dr"][mw], dr_base[mw], n_perm=1000) if cdf is not None else {"paired_t": 0.0, "perm_p_1sided": 1.0}
                    wins_f[wn] = {**m, "paired_t": pm["paired_t"], "perm_p_1s": pm["perm_p_1sided"]}
                nt = tdf[~tdf["strategy"].isin(sim.V23_STRATS)]
                new_stats = {"n": int(len(nt)), "wr_pct": round(float((nt["net_ret"] > 0).mean() * 100), 1), "mean_pct": round(float(nt["net_ret"].mean() * 100), 2), "comp_mult": round(float(np.prod(1.0 + nt["net_ret"].to_numpy(float))), 3)} if not nt.empty else {}
                fusion_res[key] = {"v23_kept": v23_kept, "v23_crowded_out": 273 - v23_kept, "new_added": new_n, "new_stats": new_stats, "n_preempt_swaps": len(sr_f.get("swaps", [])), "n_blocked": len(sr_f.get("blocked", sr_f.get("limitdown_blocked", []))), "windows": wins_f}

    # Overlap Audit & Independent Sub-Account Sleeves (80/20 & 70/30)
    sr_base_030 = _run_one(None, "030", 0.0)
    sr_base_080 = _run_one(None, "080", 30.0)
    v23_pairs = set(zip(sr_base_030["trades_df"]["buy_date"], sr_base_030["trades_df"]["code6"]))
    v23_hold = sr_base_030["hold_mask"]
    overlap_audit = {"v23_total_days": len(cal_5y), "v23_total_trades": len(v23_pairs), "v23_cash_free_days": int((~v23_hold).sum())}
    for nm, cdf in cand_dict.items():
        sub5 = cdf[cdf["buy_date"].isin(set(cal_5y))]
        sub_pairs = set(zip(sub5["buy_date"], sub5["code6"]))
        ti_5y = sub5["buy_date"].map(d2i_cal).to_numpy(dtype=int)
        on_free = int((~v23_hold[ti_5y]).sum()) if len(ti_5y) else 0
        overlap_audit[nm] = {"n_cand_5y": int(len(sub5)), "exact_trade_overlap_with_v23": int(len(sub_pairs & v23_pairs)), "cand_on_v23_free_days": on_free, "cand_on_v23_free_pct": round(on_free / max(1, len(sub5)) * 100.0, 1)}

    sleeves = {}
    for fm_lbl, dr_v in [("030bps", sr_base_030["dr"]), ("080bps", sr_base_080["dr"])]:
        ws_b = {}
        for wn, lo, hi in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("OOS_25_26", "2025-01-01", "2026-11-16"), ("VAULT_25H2_26", "2025-07-01", "2026-11-16"), ("Y2026", "2026-01-01", "2026-11-16")]:
            mw = (cal_arr >= lo) & (cal_arr <= hi)
            ds = dr_v[mw]; nav = float(np.prod(1.0 + ds)); mdd, _ = met.calc_top2_dd(ds)
            cagr = (nav ** (242.0 / max(1, int(mw.sum()))) - 1.0) * 100.0
            calmar = cagr / mdd if mdd > 1e-6 else 99.0
            ws_b[wn] = {"nav": round(nav, 4), "mdd_pct": mdd, "calmar": round(calmar, 2), "perm_p_1s": 1.0}
        sleeves[f"V232_Base_100pct_{fm_lbl}"] = ws_b
    d_idx_5y = [ctx_full["d2i"][d] for d in cal_5y]
    for sl_lbl, cdf, ds_f in [("10CM_HZ_S2", cand_dict["10CM_HIT_ZT"], True), ("20CM_HZ_S1", cand_dict["20CM_HIT_ZT"], False)]:
        r30 = eng.run_hitz_causal_sim(ctx_full, cdf, "_sc", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0030, lo_cal="2021-11-16", hi_cal="2026-11-16", n_mc=20, dual_slot=ds_f)
        r80 = eng.run_hitz_causal_sim(ctx_full, cdf, "_sc", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-11-16", hi_cal="2026-11-16", n_mc=20, dual_slot=ds_f)
        dr30 = r30["mc_dr_median_run"]["dr"][d_idx_5y]
        dr80 = r80["mc_dr_median_run"]["dr"][d_idx_5y]
        for fm_lbl, dr_v, dr_b in [("030bps", sr_base_030["dr"], dr30), ("080bps", sr_base_080["dr"], dr80)]:
            for w_v, w_b in [(0.80, 0.20), (0.70, 0.30)]:
                reb = sim.simulate_dual_track_rebal(dr_v, dr_b, w_v, w_b, cal_5y, rebal_mode="QUARTERLY", rebal_fee_bps=30.0)
                ws = {}
                for wn, lo, hi in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("OOS_25_26", "2025-01-01", "2026-11-16"), ("VAULT_25H2_26", "2025-07-01", "2026-11-16"), ("Y2026", "2026-01-01", "2026-11-16")]:
                    mw = (cal_arr >= lo) & (cal_arr <= hi)
                    ds = reb["dr"][mw]; nav = float(np.prod(1.0 + ds)); mdd, _ = met.calc_top2_dd(ds)
                    cagr = (nav ** (242.0 / max(1, int(mw.sum()))) - 1.0) * 100.0
                    calmar = cagr / mdd if mdd > 1e-6 else 99.0
                    pm = met.paired_perm_test(reb["dr"][mw], dr_v[mw], n_perm=500)
                    ws[wn] = {"nav": round(nav, 4), "mdd_pct": mdd, "calmar": round(calmar, 2), "perm_p_1s": pm["perm_p_1sided"]}
                sleeves[f"V232({int(w_v*100)})_{sl_lbl}({int(w_b*100)})_{fm_lbl}"] = ws
    return {"p5_fusion": fusion_res, "overlap_audit": overlap_audit, "sub_account_sleeves": sleeves}


def main() -> None:
    t0 = time.time()
    print("[Step 4 / Round 10] ONE-SHOT VAULT UNLOCK (2021-03-01 .. 2026-12-02) ...", flush=True)
    ctx_full = eng.build_pit_context("2026-12-02")
    ctx_tr = eng.build_pit_context("2024-12-31")
    df_full = pd.read_parquet(CACHE_DIR / "mother_pool_full_230plus.parquet")
    df_tr = pd.read_parquet(CACHE_DIR / "mother_pool_trunc2024.parquet")

    p10 = df_full[(df_full["is_20cm"] == 0) & df_full["buy_touch_zt"]].copy().reset_index(drop=True)
    p20 = df_full[(df_full["is_20cm"] == 1) & df_full["buy_touch_zt"]].copy().reset_index(drop=True)
    p10["_sc"] = s3b.score_10cm_hitz_r4(p10)
    p20["_sc"] = s3c.score_20cm_hitz_r7(p20)

    p10_tr = df_tr[(df_tr["is_20cm"] == 0) & df_tr["buy_touch_zt"]].copy().reset_index(drop=True)
    p20_tr = df_tr[(df_tr["is_20cm"] == 1) & df_tr["buy_touch_zt"]].copy().reset_index(drop=True)
    p10_tr["_sc"] = s3b.score_10cm_hitz_r4(p10_tr)
    p20_tr["_sc"] = s3c.score_20cm_hitz_r7(p20_tr)

    # 1. Standalone Multi-Fee (30bps, 50bps, 80bps, 120bps) & Full D15 Windows + 3-Period
    standalone = {}
    mono_tables = {}
    trades_to_save = []
    for nm, sub, thr, ds_prim in [("10CM_HIT_ZT", p10, 77.0, True), ("20CM_HIT_ZT", p20, 74.0, False)]:
        pass_df = sub[sub["_sc"] >= thr].copy()
        pass_df["_sub_strat"] = "D2_10cm_HZ" if nm == "10CM_HIT_ZT" else "D2_20cm_HZ"
        mono_tables[nm] = {
            "IS_21_23": calc_mono_6bin(sub, "_sc", "2021-03-01", "2023-12-31"),
            "VAL_EX924": calc_mono_6bin(sub, "_sc", "2024-01-01", "2025-06-30", ex924=True),
            "VAULT_25H2_26": calc_mono_6bin(sub, "_sc", "2025-07-01", "2026-12-02"),
            "OOS_25_26": calc_mono_6bin(sub, "_sc", "2025-01-01", "2026-12-02"),
        }
        fee_res = {}
        for fee_rt in (0.0030, 0.0050, 0.0080, 0.0120):
            flbl = f"{int(fee_rt*1e4)}bps"
            fee_res[flbl] = {}
            for ds_f, ds_lbl in [(False, "S1"), (True, "S2")]:
                r = eng.run_hitz_causal_sim(ctx_full, pass_df, "_sc", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=fee_rt, lo_cal="2021-03-01", hi_cal="2026-12-02", n_mc=20, dual_slot=ds_f)
                med = r["mc_dr_median_run"]
                p3 = eval_3periods(ctx_full, med["dr"], med["trades_df"], med["segs_list"], None, None)
                fee_res[flbl][ds_lbl] = {
                    "ew": r["ew"], "mc": r["mc_windows"], "worst": r["worst_windows"], "mc_median_detail": p3,
                }
                if flbl == "80bps" and ds_f == ds_prim:
                    t_save = med["trades_df"].copy()
                    t_save["track"] = nm
                    trades_to_save.append(t_save)
        # Pure T+1 (1d close exit) non-preempted caliber check @80bps
        r_t1 = eng.run_hitz_causal_sim(ctx_full, pass_df, "_sc", {"mode": "FIXED_HOLD", "hold_days": 1, "max_hold": 1}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2026-12-02", n_mc=20, dual_slot=ds_prim)
        fee_res["pure_t1_80bps"] = {"ew": r_t1["ew"], "mc": r_t1["mc_windows"], "worst": r_t1["worst_windows"]}
        standalone[nm] = fee_res

        print(f"\n==================== [{nm} (thr>={thr:.0f}) VAULT UNLOCK & SLIPPAGE MATRIX] ====================")
        for flbl in ("30bps", "80bps", "120bps"):
            for ds_lbl in ("S1", "S2"):
                d = fee_res[flbl][ds_lbl]
                ew = d["ew"]; mc = d["mc"]; wf = d["worst"]
                print(f"  {flbl:6s} {ds_lbl} | IS: EW={ew['IS_21_23']['mean_pct']:+5.2f}%({ew['IS_21_23']['ew_cohort_mult']:4.2f}x,n={ew['IS_21_23']['n_trades']}) MC={mc['IS_21_23']['nav']:4.2f}x | VAL: EW={ew['VAL_EX924']['mean_pct']:+5.2f}%({ew['VAL_EX924']['ew_cohort_mult']:4.2f}x) MC={mc['VAL_EX924']['nav']:4.2f}x | VAULT: EW={ew['VAULT_25H2_26']['mean_pct']:+5.2f}%({ew['VAULT_25H2_26']['ew_cohort_mult']:4.2f}x,n={ew['VAULT_25H2_26']['n_trades']},wr={ew['VAULT_25H2_26']['wr_pct']:4.1f}%) MC={mc['VAULT_25H2_26']['nav']:4.2f}x(ex3={mc['VAULT_25H2_26']['ex3_mult']:4.2f}x) | Y26: EW={ew['Y2026']['mean_pct']:+5.2f}%({ew['Y2026']['ew_cohort_mult']:4.2f}x) MC={mc['Y2026']['nav']:4.2f}x | WF_FULL={wf['FULL']['nav']:4.2f}x")
        pt1_ew, pt1_mc = fee_res["pure_t1_80bps"]["ew"], fee_res["pure_t1_80bps"]["mc"]
        print(f"  PureT1 80bps | IS: EW={pt1_ew['IS_21_23']['mean_pct']:+5.2f}% MC={pt1_mc['IS_21_23']['nav']:4.2f}x | VAL: EW={pt1_ew['VAL_EX924']['mean_pct']:+5.2f}% MC={pt1_mc['VAL_EX924']['nav']:4.2f}x | VAULT: EW={pt1_ew['VAULT_25H2_26']['mean_pct']:+5.2f}% MC={pt1_mc['VAULT_25H2_26']['nav']:4.2f}x(ex3={pt1_mc['VAULT_25H2_26']['ex3_mult']:4.2f}x) | Y26: EW={pt1_ew['Y2026']['mean_pct']:+5.2f}% MC={pt1_mc['Y2026']['nav']:4.2f}x")
        print(f"  -- {nm} Monotonicity @80bps --")
        for pnm, rows_m in mono_tables[nm].items():
            print(f"    {pnm:13s}: " + " | ".join(f"{x['bin']}:{x['mean_pct']:+.2f}%({x['n']},s={x['seal_pct']}%)" for x in rows_m))

    pd.concat(trades_to_save, ignore_index=True).to_csv(OUT_DIR / "trades_best.csv", index=False)

    # 2. Perturbations (Threshold neighborhood + +/-20% 12-draw Pillar Weight Perturbation)
    pert_res = {}
    rng = np.random.default_rng(20261203)
    for nm, sub, base_thr, ds_f, s_pert_fn, p_keys in [
        ("10CM_HIT_ZT", p10, 77.0, True, score_10cm_pert, ("p1", "p2", "p3", "p4", "p5")),
        ("20CM_HIT_ZT", p20, 74.0, False, score_20cm_pert, ("p1", "p2", "p3", "p4")),
    ]:
        t_rows = []
        for thr in [base_thr - 5, base_thr - 3, base_thr - 1, base_thr, base_thr + 1, base_thr + 3, base_thr + 5]:
            r = eng.run_hitz_causal_sim(ctx_full, sub[sub["_sc"] >= thr], "_sc", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2026-12-02", n_mc=15, dual_slot=ds_f)
            ew = r["ew"]; mc = r["mc_windows"]
            t_rows.append({
                "thr": thr, "is_ew_m": ew["IS_21_23"]["mean_pct"], "is_mc": mc["IS_21_23"]["nav"],
                "val_ew_m": ew["VAL_EX924"]["mean_pct"], "val_mc": mc["VAL_EX924"]["nav"],
                "vault_ew_m": ew["VAULT_25H2_26"]["mean_pct"], "vault_ew_mult": ew["VAULT_25H2_26"]["ew_cohort_mult"],
                "vault_mc": mc["VAULT_25H2_26"]["nav"], "full_mc": mc["FULL"]["nav"], "full_ex3": mc["FULL"]["ex3_mult"],
            })
        w_rows = []
        for d_i in range(12):
            wm = {k: float(rng.uniform(0.80, 1.20)) for k in p_keys}
            tmp = sub.copy(); tmp["_sc"] = s_pert_fn(tmp, wm)
            r = eng.run_hitz_causal_sim(ctx_full, tmp[tmp["_sc"] >= base_thr], "_sc", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2026-12-02", n_mc=10, dual_slot=ds_f)
            ew = r["ew"]; mc = r["mc_windows"]
            w_rows.append({
                "draw": d_i + 1, "is_ew_m": ew["IS_21_23"]["mean_pct"], "vault_ew_m": ew["VAULT_25H2_26"]["mean_pct"],
                "oos_ew_m": ew["OOS_25_26"]["mean_pct"], "is_mc": mc["IS_21_23"]["nav"], "vault_mc": mc["VAULT_25H2_26"]["nav"],
                "beat_csi_vault": ew["VAULT_25H2_26"]["excess_csi300_pp"] > 0 or mc["VAULT_25H2_26"]["excess_csi300_pp"] > 0,
            })
        pert_res[nm] = {"threshold_grid": t_rows, "weight_pert_12": w_rows}
        print(f"\n  -- {nm} Threshold Grid (@80bps) --\n" + pd.DataFrame(t_rows).to_string(index=False))

    # 3. Physical 2024-12-31 Truncation Zero-Drift Proof
    safe_dt = "2024-12-16"
    trunc_proof = {}
    for nm, sub_f, sub_t, thr, ds_f in [("10CM_HIT_ZT", p10, p10_tr, 77.0, True), ("20CM_HIT_ZT", p20, p20_tr, 74.0, False)]:
        rf = eng.run_hitz_causal_sim(ctx_full, sub_f[sub_f["_sc"] >= thr], "_sc", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2026-12-02", n_mc=1, dual_slot=ds_f)
        rt = eng.run_hitz_causal_sim(ctx_tr, sub_t[sub_t["_sc"] >= thr], "_sc", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2024-12-31", n_mc=1, dual_slot=ds_f)
        s_idx = ctx_tr["d2i"][safe_dt]
        dr_f = rf["mc_dr_median_run"]["dr"][: s_idx + 1]
        dr_t = rt["mc_dr_median_run"]["dr"][: s_idx + 1]
        max_dr_diff = float(np.max(np.abs(dr_f - dr_t)))
        tf = rf["worst_trades"][rf["worst_trades"]["exit_date"] <= safe_dt].reset_index(drop=True)
        tt = rt["worst_trades"][rt["worst_trades"]["exit_date"] <= safe_dt].reset_index(drop=True)
        assert len(tf) == len(tt)
        max_tr_diff = float(np.max(np.abs(tf["net_ret"].to_numpy() - tt["net_ret"].to_numpy())))
        assert max_dr_diff == 0.0 and max_tr_diff == 0.0
        trunc_proof[nm] = {"cutoff": "2024-12-31", "safe_dt": safe_dt, "n_closed": len(tt), "max_dr_diff": max_dr_diff, "max_tr_diff": max_tr_diff, "pass": True}
        print(f"  [TRUNC PASS] {nm} <= {safe_dt}: n_closed={len(tt)}, max_dr_diff={max_dr_diff}, max_tr_diff={max_tr_diff}")

    # 4. Q8 Top-5 Raw Price Arithmetic Audit
    q8_res = {}
    for nm, sub, thr in [("10CM_HIT_ZT", p10, 77.0), ("20CM_HIT_ZT", p20, 74.0)]:
        r = eng.run_hitz_causal_sim(ctx_full, sub[sub["_sc"] >= thr], "_sc", {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, fee_rt=0.0080, lo_cal="2021-03-01", hi_cal="2026-12-02", n_mc=1)
        q8_res[nm] = q8_top5_raw_audit(ctx_full, r["score_trades"], fee_rt=0.0080)
        print(f"  [Q8 AUDIT {nm}]\n" + pd.DataFrame(q8_res[nm]).to_string(index=False))

    # 5. Auxiliary 53-day auction.db diagnostic on VAULT candidates (2026-09-08..2026-11-23)
    con_auc = sqlite3.connect(f"file:{eng.DATA_DIR}/auction/auction.db?mode=ro", uri=True)
    auc_df = pd.read_sql_query("SELECT code, date, price, prevclose, vol, amount, bidsz1, asksz1 FROM snapf WHERE ts >= '09:25:00' AND date >= '2026-09-08' AND date <= '2026-11-23'", con_auc)
    con_auc.close()
    auc_df = auc_df.sort_values(["date", "code"]).drop_duplicates(["date", "code"], keep="last")
    auc_df["code6"] = auc_df["code"].astype(str).str[:6].str.zfill(6)
    auc_df["auc_bid_ask_ratio"] = auc_df["bidsz1"].fillna(0) / np.maximum(auc_df["asksz1"].fillna(1), 1.0)
    auc_diag = {}
    for nm, sub, thr in [("10CM_HIT_ZT", p10, 77.0), ("20CM_HIT_ZT", p20, 74.0)]:
        m_w = sub[(sub["_sc"] >= thr) & (sub["buy_date"] >= "2026-09-08") & (sub["buy_date"] <= "2026-11-23")].merge(auc_df, left_on=["buy_date", "code6"], right_on=["date", "code6"], how="inner")
        if len(m_w):
            r80 = m_w["r_touch_ztext"] - 0.0050
            auc_diag[nm] = {"n_matched": int(len(m_w)), "mean_amt_wan": round(float(m_w["amount"].mean() / 1e4), 1), "mean_bid_ask_ratio": round(float(m_w["auc_bid_ask_ratio"].mean()), 2), "seal_pct": round(float(m_w["buy_is_zt"].mean() * 100), 1), "mean_80bps_pct": round(float(r80.mean() * 100), 2)}
        else:
            auc_diag[nm] = {"n_matched": 0}
    print("  [Auxiliary 53-day auction.db VAULT diag]:", json.dumps(auc_diag))

    # 6. V23.2 Overlap & Rank-9 Empty-Slot Zero-Crowding-Out Fusion + Sub-Account Sleeves
    p10_pass = p10[p10["_sc"] >= 77.0].copy(); p10_pass["_sub_strat"] = "D2_10cm_HZ"
    p20_pass = p20[p20["_sc"] >= 74.0].copy(); p20_pass["_sub_strat"] = "D2_20cm_HZ"
    v23_bundle = run_v232_rank9_hitz_fusion(ctx_full, {"10CM_HIT_ZT": p10_pass, "20CM_HIT_ZT": p20_pass})
    print("\n=== [V23.2 OVERLAP & RANK-9 EMPTY-SLOT FUSION] ===")
    print("  Overlap:", json.dumps(v23_bundle["overlap_audit"]))
    for k, v in v23_bundle["p5_fusion"].items():
        w = v["windows"]
        print(f"  {k:28s} | kept={v['v23_kept']}/273 (+{v['new_added']:3d} new, swaps={v['n_preempt_swaps']}) | 5Y={w['FULL_5Y']['nav']:9.2e}x cal={w['FULL_5Y']['calmar']:5.1f} p={w['FULL_5Y']['perm_p_1s']:.3f} | OOS={w['OOS_25_26']['nav']:8.2f}x (p={w['OOS_25_26']['perm_p_1s']:.3f}) | VAULT={w['VAULT_25H2_26']['nav']:6.2f}x | Y26={w['Y2026']['nav']:6.2f}x")
    print("\n=== [INDEPENDENT SUB-ACCOUNT PARALLEL SLEEVES] ===")
    for k, ws in v23_bundle["sub_account_sleeves"].items():
        print(f"  {k:34s} | 5Y={ws['FULL_5Y']['nav']:9.2e}x mdd={ws['FULL_5Y']['mdd_pct']:4.1f}% cal={ws['FULL_5Y']['calmar']:5.1f} | OOS={ws['OOS_25_26']['nav']:8.2f}x(p={ws['OOS_25_26']['perm_p_1s']:.3f}) | VAULT={ws['VAULT_25H2_26']['nav']:6.2f}x | Y26={ws['Y2026']['nav']:6.2f}x")

    # 7. Save comprehensive summary.json
    r9_hist = json.loads((CACHE_DIR / "frozen_r9_summary.json").read_text(encoding="utf-8"))
    summary_obj = {
        "meta": {
            "study_dir": str(OUT_DIR),
            "is_window": "2021-03-01..2023-12-31",
            "val_window": "2024-01-01..2025-06-30 (ex924)",
            "vault_window": "2025-07-01..2026-12-02",
            "oos_window": "2025-01-01..2026-12-02",
            "d12_zero_yfinance": True,
            "n_unique_pit_factors": 322,
            "intraday_5m_coverage_audit": json.loads((CACHE_DIR / "step2_is_landscape.json").read_text())["cov_5m"],
        },
        "scorecards": {
            "10CM_HIT_ZT_R4": {"base": 50.0, "threshold": 77.0, "exit": "ZT_EXTEND(min=1d, max=4d, DtDefer)", "slot": "Dual-Slot S2 (and S1/EW)", "n_terms": 23},
            "20CM_HIT_ZT_R7": {"base": 50.0, "threshold": 74.0, "exit": "ZT_EXTEND(min=1d, max=4d, DtDefer)", "slot": "Single-Slot S1 (and S2/EW)", "n_terms": 22},
        },
        "monotonicity_tables": mono_tables,
        "rounds_1to9_iteration_summary": r9_hist["evolution"],
        "standalone_vault_and_slippage": standalone,
        "perturbation": pert_res,
        "truncation_proof": trunc_proof,
        "q8_top5_audit": q8_res,
        "auction_db_53d_vault_diag": auc_diag,
        "v232_fusion_and_sleeves": v23_bundle,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(met.sanitize_json(summary_obj), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 4 / Round 10 COMPLETE in {time.time()-t0:.1f}s] Saved summary.json & trades_best.csv")


if __name__ == "__main__":
    main()
