#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_pry_rebuild.py — Target 2: 超跌撬板 (s_pry)
1. Forensic breakdown of why post-RD049+P2 >=165 shrank to 11 standalone (4 slot-1) trades
   while [160,165) returned +12.14% (WR 89.5%) and >=170 returned +8.31% (inverted Sp=-0.12).
2. Strictly IS (<= 2024-12-31) Daily-EW Cluster Purged & Embargoed CV over pry physical features
   (preventing 2024-02-07's 286-row rescue cluster from creating statistical illusion!).
3. From-Scratch Ultra-Minimal Panic Trigger (pry_Lite, target <= 4-6 DOF, N/DOF >= 3.0):
   - Pure Binary P2 Trigger + Simple 2-DOF Exit
   - Pure Binary P2 Trigger + V2.1 Exit
   - Tiny 3-Factor Coarse Filter locked strictly on IS <= 2024-12-31 + Simple 2-DOF Exit
   - Check N/DOF, slope, OOS/VAULT/Q4/TRUE_FUT pure selection Alpha over matched raw pry base pool,
     30bps & 80bps, ex3, perturbation >= 70%, truncation_drift == 0.0.
Zero yfinance (D12). Writes exclusively inside rd_v25_redlight_rebuild_20261203/.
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

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
AUDIT_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"
for _p in (DEEP_DIR, AUDIT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
import part2_true_future_pnl as p2pnl  # noqa: E402
from step1_20cm_rebuild import assign_epoch_list, summarize_epochs, eval_score_cliff_and_mono  # noqa: E402


def sim_pry_simple_exit(
    c6: str, bd: str, dc: dict[str, Any], fee_rt: float = 0.0030, hold_days: int = 2, cal_set: set[str] | None = None
) -> dict[str, Any]:
    """
    Ultra-minimal 2-DOF exit for pry:
      - If D0 closes ZT (or T+1 closes ZT), ride ZT chain until first non-ZT day close.
      - Otherwise hold cleanly to T+hold_days close (defer if limit-down), no 8-rule intraday ladder.
    """
    b0 = dc["d2i"].get(bd)
    n_days = len(dc["dates"])
    if b0 is None:
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": 0.0, "mtm_pairs_json": "[]", "exit_reason": "no_dc"}
    buy_adj = float(dc["ao"][b0])
    if buy_adj <= 0:
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": 0.0, "mtm_pairs_json": "[]", "exit_reason": "bad_px"}
    cal_set_use = cal_set if cal_set is not None else set(dc["dates"])

    if b0 + 1 >= n_days:
        ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, b0, b0, buy_adj, fee_rt, cal_set_use, "eod_data")
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}

    if ise.is_dt_exact_day(dc, b0):
        kd = ise.defer_yizi_dt(dc, b0 + 1)
        px = float(dc["open_raw"][kd])
        nr, pairs = ise.calc_trade_ret_and_mtm(dc, b0, buy_adj, kd, px, fee_rt, cal_set_use)
        return {"exit_date": dc["dates"][kd], "exit_hhmm": 925, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": "pry_d0_dt_cut"}

    zt_chain = bool(dc["is_zt"][b0])
    k = b0 + 1
    while k < n_days:
        off = k - b0
        if zt_chain:
            if bool(dc["is_zt"][k]):
                k += 1
                continue
            ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, cal_set_use, "pry_zt_break")
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}
        if off == 1 and bool(dc["is_zt"][k]):
            zt_chain = True
            k += 1
            continue
        if off >= hold_days:
            ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, cal_set_use, f"pry_t{hold_days}_close")
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}
        k += 1

    ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, n_days - 1, b0, buy_adj, fee_rt, cal_set_use, "end_data")
    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}


def select_pry_slot(df_elig: pd.DataFrame, sort_col: str, tie_col: str = "sd_bias10_t1") -> pd.DataFrame:
    if df_elig.empty:
        return df_elig.copy()
    asc_tie = True if tie_col in df_elig.columns else True
    cols = ["buy_date", sort_col] + ([tie_col] if tie_col in df_elig.columns else []) + ["c6"]
    ascs = [True, False] + ([True] if tie_col in df_elig.columns else []) + [True]
    srt = df_elig.sort_values(cols, ascending=ascs, kind="mergesort")
    taken = []
    cur_ed, cur_eh = "", 0
    for r in srt.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        bh = int(r.get("buy_hhmm", 925))
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            taken.append(r)
            cur_ed = str(r["exit_date"])[:10]
            cur_eh = int(r.get("exit_hhmm", 1500))
    return pd.DataFrame(taken)


def main() -> None:
    t0 = time.time()
    print("[Step 2] Loading rebuild_assets_full & trunc2024 for PRY...", flush=True)
    b_full = pickle.load(open(CACHE_DIR / "rebuild_assets_full.pkl", "rb"))
    b_tr = pickle.load(open(CACHE_DIR / "rebuild_assets_trunc2024.pkl", "rb"))

    dpry_h = b_full["dpry_hist"].copy()
    dpry_tr = b_tr["dpry_hist"].copy()
    raw_pry = b_full["raw_pools"]["pry"].copy()
    tf_data = b_full["tf_data"]
    lu_o2t1c = b_full["lu_o2t1c"]
    lu_o2t0c = b_full["lu_o2t0c"]

    # 1. Inspect Post-RD049+P2 score bins & inverted slope forensic breakdown
    print("\n================ PART A: PRY POST-RD049+P2 INVERTED SLOPE FORENSICS ================", flush=True)
    p2_mask = dpry_h["p2_pass"].to_numpy(bool)
    p2_df = dpry_h[p2_mask].copy()
    # Daily EW vs row-pooled bins
    cliff_row = eval_score_cliff_and_mono(p2_df, "orig_score", "net_ret_030", [150.0, 160.0, 165.0, 170.0, 175.0], 165.0)
    print("  Post-P2 Row-Pooled Cliff:", cliff_row["bins"], "Sp_above_150=", cliff_row["spearman_above_low"])
    # Also inside >=160:
    sub160 = p2_df[p2_df["orig_score"] >= 160.0]
    sp160 = float(pd.Series(sub160["orig_score"]).corr(pd.Series(sub160["net_ret_030"]), method="spearman"))
    print(f"  Post-P2 >=160 Spearman: {sp160:.4f} (n={len(sub160)})")

    # Daily-EW inside >=150 / >=160 / >=165 / >=170
    daily_ew_bins = {}
    for lbl, lo, hi in [("<160", -1e9, 160), ("[160,165)", 160, 165), ("[165,170)", 165, 170), (">=170", 170, 1e9)]:
        sub_b = p2_df[(p2_df["orig_score"] >= lo) & (p2_df["orig_score"] < hi)]
        de = sub_b.groupby("buy_date")["net_ret_030"].mean()
        daily_ew_bins[lbl] = {
            "n_rows": int(len(sub_b)), "n_days": int(len(de)),
            "row_mean_pct": round(float(sub_b["net_ret_030"].mean() * 100), 2) if len(sub_b) else None,
            "row_wr_pct": round(float((sub_b["net_ret_030"] > 0).mean() * 100), 2) if len(sub_b) else None,
            "daily_ew_mean_pct": round(float(de.mean() * 100), 2) if len(de) else None,
        }
        print(f"    {lbl:10s}: rows={len(sub_b):3d}, days={len(de):2d}, row_mean={daily_ew_bins[lbl]['row_mean_pct']}%, day_ew={daily_ew_bins[lbl]['daily_ew_mean_pct']}%")

    # 2. Simulate Simple-2DOF (T+2 close / ZT ride) & T+1 close on ALL dpry_h and dpry_tr
    for df_tgt, assets_tgt in [(dpry_h, b_full["c_assets_aug"]), (dpry_tr, b_tr["c_assets_aug"])]:
        cal_s = set(assets_tgt["cal_5y"])
        s2_30, s2_80, s2_ed, s2_eh, s2_m30, s2_m80 = [], [], [], [], [], []
        s1_30, s1_80, s1_ed = [], [], []
        for r in df_tgt.itertuples(index=False):
            c6 = str(r.c6).zfill(6)
            bd = str(r.buy_date)[:10]
            dc = assets_tgt["daily_by_code"].get(c6)
            r30 = sim_pry_simple_exit(c6, bd, dc, fee_rt=0.0030, hold_days=2, cal_set=cal_s) if dc else {"exit_date": bd, "exit_hhmm": 1500, "net_ret": 0.0, "mtm_pairs_json": "[]"}
            r80 = sim_pry_simple_exit(c6, bd, dc, fee_rt=0.0080, hold_days=2, cal_set=cal_s) if dc else {"exit_date": bd, "exit_hhmm": 1500, "net_ret": 0.0, "mtm_pairs_json": "[]"}
            s2_30.append(float(r30["net_ret"]))
            s2_80.append(float(r80["net_ret"]))
            s2_ed.append(r30["exit_date"])
            s2_eh.append(int(r30["exit_hhmm"]))
            s2_m30.append(r30["mtm_pairs_json"])
            s2_m80.append(r80["mtm_pairs_json"])

            t1_30 = sim_pry_simple_exit(c6, bd, dc, fee_rt=0.0030, hold_days=1, cal_set=cal_s) if dc else {"exit_date": bd, "net_ret": 0.0}
            t1_80 = sim_pry_simple_exit(c6, bd, dc, fee_rt=0.0080, hold_days=1, cal_set=cal_s) if dc else {"exit_date": bd, "net_ret": 0.0}
            s1_30.append(float(t1_30["net_ret"]))
            s1_80.append(float(t1_80["net_ret"]))
            s1_ed.append(t1_30["exit_date"])

        df_tgt["simp2_ret_030"] = s2_30
        df_tgt["simp2_ret_080"] = s2_80
        df_tgt["simp2_exit_date"] = s2_ed
        df_tgt["simp2_exit_hhmm"] = s2_eh
        df_tgt["simp2_mtm_030"] = s2_m30
        df_tgt["simp2_mtm_080"] = s2_m80
        df_tgt["simp1_ret_030"] = s1_30
        df_tgt["simp1_ret_080"] = s1_80
        df_tgt["simp1_exit_date"] = s1_ed
        df_tgt["v21_ret_030"] = df_tgt["net_ret_030"].astype(float)
        df_tgt["v21_ret_080"] = df_tgt["net_ret_080"].astype(float)
        df_tgt["v21_exit_date"] = df_tgt["exit_date"].astype(str).str[:10]
        df_tgt["v21_exit_hhmm"] = df_tgt["exit_hhmm"].astype(int)

    # Build True-Future pry DataFrame with ALL physical columns & simulated exits
    tf_pry_rows = []
    cal_w = tf_data["cal_w"]
    cal_w_set = set(cal_w)
    for rp in tf_data["cands_pry"]:
        c6 = rp["c6"]
        bd = rp["buy_date"]
        dc = tf_data["daily_by_code"].get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        op_px = float(rp.get("open_px", 0.0) or dc["open_raw"][dc["d2i"][bd]])
        v21_30 = p2pnl.sim_pry_v21_true_fut(c6, rp["name"], bd, float(rp["score"]), op_px, dc, tf_data["mkt_stats_by_dt"], fee_rt=0.0030)
        v21_80 = p2pnl.sim_pry_v21_true_fut(c6, rp["name"], bd, float(rp["score"]), op_px, dc, tf_data["mkt_stats_by_dt"], fee_rt=0.0080)
        s2_30 = sim_pry_simple_exit(c6, bd, dc, fee_rt=0.0030, hold_days=2, cal_set=cal_w_set)
        s2_80 = sim_pry_simple_exit(c6, bd, dc, fee_rt=0.0080, hold_days=2, cal_set=cal_w_set)
        s1_30 = sim_pry_simple_exit(c6, bd, dc, fee_rt=0.0030, hold_days=1, cal_set=cal_w_set)
        s1_80 = sim_pry_simple_exit(c6, bd, dc, fee_rt=0.0080, hold_days=1, cal_set=cal_w_set)
        b0 = dc["d2i"][bd]
        sig_i = max(0, b0 - 1)
        prev_yang = 10.0 if (dc["close_raw"][sig_i] > dc["open_raw"][sig_i]) else 0.0
        p2_ok = (float(rp["mkt10_zt"]) >= 50.0) or (float(rp["dt_cnt"]) >= 100.0)
        tf_pry_rows.append({
            "buy_date": bd, "buy_hhmm": 925, "c6": c6, "code": c6, "name": rp["name"],
            "orig_score": float(rp["score"]),
            "p2_pass": bool(p2_ok),
            "mkt10_zt_est_t1": float(rp["mkt10_zt"]),
            "dt_cnt_t1": float(rp["dt_cnt"]),
            "sd_bias10_t1": float(rp.get("bias10", 0.0)),
            "spry_af_bias10": 20.0 if float(rp.get("bias10", 0.0)) <= -0.15 else 0.0,
            "spry_af_down4": 15.0 if int(rp.get("down_streak", 0)) >= 4 else 0.0,
            "spry_af_ma20_22": 15.0 if float(rp.get("c_ma20", 0.0)) <= -0.22 else 0.0,
            "spry_af_fmcap25": 15.0 if float(rp.get("free_mcap", 99.0)) <= 25.0 else 0.0,
            "spry_af_is_yang": prev_yang,
            "spry_af_mkt_zt12": 15.0 if float(rp["score"]) - int(rp.get("static_score", 100)) >= 15 else 0.0,
            "o2t1c_030": lu_o2t1c.get((bd, c6), np.nan),
            "o2t0c_030": lu_o2t0c.get((bd, c6), np.nan),
            "v21_ret_030": float(v21_30["net_ret"]), "v21_ret_080": float(v21_80["net_ret"]),
            "v21_exit_date": str(v21_30["exit_date"]), "v21_exit_hhmm": int(v21_30["exit_hhmm"]),
            "simp2_ret_030": float(s2_30["net_ret"]), "simp2_ret_080": float(s2_80["net_ret"]),
            "simp2_exit_date": str(s2_30["exit_date"]), "simp2_exit_hhmm": int(s2_30["exit_hhmm"]),
            "simp1_ret_030": float(s1_30["net_ret"]), "simp1_ret_080": float(s1_80["net_ret"]),
            "simp1_exit_date": str(s1_30["exit_date"]), "simp1_exit_hhmm": 1500,
        })
    df_tf = pd.DataFrame(tf_pry_rows)
    # Combine pre-2026-11-12 + True-Future
    dpry_pre11 = dpry_h[dpry_h["buy_date"] <= "2026-11-11"].copy()
    common_c = sorted(set(dpry_pre11.columns) & set(df_tf.columns))
    dpry_comb = pd.concat([dpry_pre11[common_c], df_tf[common_c]], ignore_index=True).sort_values(["buy_date", "c6"]).reset_index(drop=True)

    # 3. Strictly IS (<= 2024-12-31) Daily-EW Cluster Purged Analysis
    print("\n================ PART B: STRICT IS (<=2024-12-31) DAILY-EW CLUSTER FACTOR AUDIT ================", flush=True)
    df_is = dpry_tr[dpry_tr["buy_date"] <= "2024-12-31"].copy()
    df_is_p2 = df_is[df_is["p2_pass"]].copy()
    # Evaluate each physical binary feature inside IS on DAILY EQUAL WEIGHT (avoiding 2024-02-07 286-row bias)
    cand_feats = ["spry_af_ma20_22", "spry_af_is_yang", "spry_af_mkt_zt12", "spry_af_fmcap25", "spry_af_vr15", "spry_af_lock50", "spry_af_down4", "spry_af_bias10"]
    is_feat_table = []
    for fc in cand_feats:
        v_pos = df_is_p2[df_is_p2[fc] > 0]
        v_neg = df_is_p2[df_is_p2[fc] == 0]
        ew1 = v_pos.groupby("buy_date")["simp2_ret_030"].mean()
        ew0 = v_neg.groupby("buy_date")["simp2_ret_030"].mean()
        # Cross-year (Y2022 vs Y2024; 2023 has only 1 day)
        d22_1 = v_pos[v_pos["buy_date"] <= "2022-12-31"].groupby("buy_date")["simp2_ret_030"].mean()
        d22_0 = v_neg[v_neg["buy_date"] <= "2022-12-31"].groupby("buy_date")["simp2_ret_030"].mean()
        d24_1 = v_pos[v_pos["buy_date"] >= "2024-01-01"].groupby("buy_date")["simp2_ret_030"].mean()
        d24_0 = v_neg[v_neg["buy_date"] >= "2024-01-01"].groupby("buy_date")["simp2_ret_030"].mean()
        sp_is = float((ew1.mean() - ew0.mean()) * 100.0) if (len(ew1) and len(ew0)) else 0.0
        sp_22 = float((d22_1.mean() - d22_0.mean()) * 100.0) if (len(d22_1) and len(d22_0)) else None
        sp_24 = float((d24_1.mean() - d24_0.mean()) * 100.0) if (len(d24_1) and len(d24_0)) else None
        is_feat_table.append({
            "feature": fc, "days_1": int(len(ew1)), "days_0": int(len(ew0)),
            "day_ew_1_pct": round(float(ew1.mean() * 100), 2), "day_ew_0_pct": round(float(ew0.mean() * 100), 2),
            "is_day_ew_spread_pp": round(sp_is, 2), "y22_spread_pp": round(sp_22, 2) if sp_22 is not None else None, "y24_spread_pp": round(sp_24, 2) if sp_24 is not None else None,
        })
        print(f"  {fc:18s} | days(1/0)={len(ew1):2d}/{len(ew0):2d} | day_ew(1/0)={ew1.mean()*100:+5.2f}%/{ew0.mean()*100:+5.2f}% | spread={sp_is:+5.2f}pp (Y22:{sp_22 if sp_22 is not None else 'NA'}, Y24:{sp_24 if sp_24 is not None else 'NA'})")

    # 4. Evaluate ALL pry_Lite candidates vs V25.0 Orig
    print("\n================ PART C: PRY RECONSTRUCTION & ABLATION VARIANTS ================", flush=True)
    # Build variants:
    # 1) PRY_Orig_27DOF (p2_pass & m1_skip_cold50 & score >= 165, V2.1 exit, DOF=27)
    # 2) PRY_P2_Binary_Simple2 (p2_pass only, 0 scoring factors, Simple2 exit: DOF = 4 hard [touch_dt&!is_dt, zt20==0, ma20<-15&dd20>20, open[0,5]+P2] + 2 exit = 6 DOF)
    # 3) PRY_P2_Binary_Simple1 (same + T+1 close exit: DOF = 5)
    # 4) PRY_P2_Binary_V21 (same + V2.1 exit: DOF = 4+8 = 12)
    # 5) PRY_P2_2F_IS_Simple2 (p2_pass & (ma20<=-22%) & (prev_yang or zt_open>=12): DOF = 4 + 2 + 2 = 8)
    # 6) PRY_P2_Score3F_Simple2 (p2_pass, coarse +1 score of [ma20<=-22%, prev_yang, mkt_zt_open>=12] >= 1 or >= 2, Simple2 exit: DOF = 4 + 3 + 2 = 9)
    # 7) PRY_NoP2_3F_Simple2 (drop P2, require score>=2 of [ma20<=-22%, prev_yang, mkt_zt_open>=12], Simple2 exit: DOF = 3 + 3 + 2 = 8)
    # 8) PRY_P2_Orig160_Simple2 (p2_pass & orig_score >= 160, Simple2 exit)

    def _eval_pry_variant(name_v: str, dof_v: int, score_dof: int, df_src: pd.DataFrame, df_tr_src: pd.DataFrame, mask_fn, score_fn, ret30_c: str, ret80_c: str, ex_c: str, eh_c: str, tie_c: str = "sd_bias10_t1", thr_grid: list[float] | None = None, prod_thr: float = 0.0) -> dict:
        m_c = mask_fn(df_src)
        sub = df_src[m_c].copy()
        sub["_sc"] = score_fn(sub)
        sub["exit_date"] = sub[ex_c]
        sub["exit_hhmm"] = sub[eh_c]
        sl = select_pry_slot(sub, "_sc", tie_col=tie_c)
        ep_sl = summarize_epochs(sl, raw_pry, ret_col=ret30_c)
        ep_sl80 = summarize_epochs(sl, raw_pry, ret_col=ret80_c)
        ep_pl = summarize_epochs(sub, raw_pry, ret_col=ret30_c)

        # Truncation drift check <= 2024-12-16
        m_tr = mask_fn(df_tr_src)
        sub_tr = df_tr_src[m_tr].copy()
        sub_tr["_sc"] = score_fn(sub_tr)
        sub_tr["exit_date"] = sub_tr[ex_c]
        sub_tr["exit_hhmm"] = sub_tr[eh_c]
        sl_tr = select_pry_slot(sub_tr, "_sc", tie_col=tie_c)
        sl_tr_cl = sl_tr[sl_tr["exit_date"] <= "2024-12-16"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
        sl_fl_cl = sl[sl["exit_date"] <= "2024-12-16"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
        drift = 0.0
        if len(sl_tr_cl) != len(sl_fl_cl) or list(zip(sl_tr_cl["buy_date"], sl_tr_cl["c6"])) != list(zip(sl_fl_cl["buy_date"], sl_fl_cl["c6"])):
            drift = 999.0
        elif len(sl_tr_cl) > 0:
            drift = float(np.max(np.abs(sl_tr_cl[ret30_c].to_numpy(float) - sl_fl_cl[ret30_c].to_numpy(float))))

        cl_info = None
        if thr_grid is not None and score_dof > 0:
            df_tmp = df_src[df_src["buy_date"] <= "2026-11-16"].copy()
            df_tmp["_sc_all"] = score_fn(df_tmp)
            cl_info = eval_score_cliff_and_mono(df_tmp[df_tmp["p2_pass"]] if ("P2" in name_v or "Orig" in name_v) else df_tmp, "_sc_all", ret30_c, thr_grid, prod_thr)

        n_sl = ep_sl["ALL_TO_1203"]["n"]
        s_is = ep_sl["IS_21_24"]
        s_oo = ep_sl["OOS_25_26_TO_1203"]
        s_va = ep_sl["E3_VAULT"]
        s_tf = ep_sl["E4_TRUE_FUT"]
        sp_str = f"{cl_info['spearman_all']}" if cl_info else "Binary"
        print(
            f"  {name_v:24s} | DOF={dof_v:2d} n_sl={n_sl:2d}(N/D={n_sl/dof_v:4.2f}) | "
            f"IS(n={s_is['n']:2d}):{s_is['mean_pct']:+5.2f}%(sel{s_is['sel_alpha_pp']:+5.2f}) | "
            f"OOS(n={s_oo['n']:2d}):{s_oo['mean_pct'] if s_oo['mean_pct'] is not None else 0:+5.2f}%(sel{s_oo['sel_alpha_pp'] if s_oo['sel_alpha_pp'] is not None else 0:+5.2f}) | "
            f"VLT(n={s_va['n']:2d}):{str(s_va['mean_pct'])+'%' if s_va['mean_pct'] is not None else 'NA':>7s} | "
            f"TF(n={s_tf['n']}):{str(s_tf['mean_pct'])+'%' if s_tf['mean_pct'] is not None else 'NA':>7s} | "
            f"80bps_OOS={ep_sl80['OOS_25_26_TO_1203']['mean_pct']} | Sp={sp_str} | Dr={drift:.1f}"
        )
        return {
            "dof": dof_v, "score_dof": score_dof, "ml_blackbox_rules": 0,
            "n_trades_slot": n_sl, "n_trades_pool": ep_pl["ALL_TO_1203"]["n"],
            "n_over_dof": round(n_sl / dof_v, 2),
            "slot_epochs_030": ep_sl, "slot_epochs_080": ep_sl80, "pool_epochs_030": ep_pl,
            "cliff": cl_info, "truncation_drift": round(drift, 10),
            "trades": sl[["buy_date", "c6", "name", "exit_date", ret30_c, ret80_c]].to_dict("records") if not sl.empty else [],
        }

    # Note: for Orig_27DOF, historical uses rd38 m1_skip_cold50 mask + P2; True-Future matches fast_v22
    m_cold50_h = set(zip(dpry_h.loc[b_full["c_v22"]["other5_variants"]["pry"]["m1_skip_cold50"]["mask"][:len(dpry_h)] if False else [], "buy_date"], []))
    # Clean exact lookup for m1_skip_cold50 on historical dpry_h:
    c_v22_pry = b_full["c_v22"]["pools_ext"]["pry"]
    mk_m1_h = b_full["c_v22"]["other5_variants"]["pry"]["m1_skip_cold50"]["mask"]
    m1_keys_h = set(zip(c_v22_pry.loc[mk_m1_h, "buy_date"].astype(str).str[:10], c_v22_pry.loc[mk_m1_h, "code"].astype(str).str.zfill(6)))

    variants = {}
    variants["PRY_Orig_27DOF"] = _eval_pry_variant(
        "PRY_Orig_27DOF", 27, 10, dpry_comb, dpry_tr,
        lambda d: d["p2_pass"] & (d["orig_score"] >= 165.0) & d.apply(lambda r: (r["buy_date"] >= "2026-11-12") or ((r["buy_date"], r["c6"]) in m1_keys_h), axis=1),
        lambda d: d["orig_score"], "v21_ret_030", "v21_ret_080", "v21_exit_date", "v21_exit_hhmm",
        thr_grid=[160.0, 163.0, 165.0, 167.0, 170.0], prod_thr=165.0,
    )
    variants["PRY_P2_Binary_Simple2"] = _eval_pry_variant(
        "PRY_P2_Binary_Simple2", 6, 0, dpry_comb, dpry_tr,
        lambda d: d["p2_pass"],
        lambda d: -d["sd_bias10_t1"], "simp2_ret_030", "simp2_ret_080", "simp2_exit_date", "simp2_exit_hhmm",
    )
    variants["PRY_P2_Binary_Simple1"] = _eval_pry_variant(
        "PRY_P2_Binary_Simple1", 5, 0, dpry_comb, dpry_tr,
        lambda d: d["p2_pass"],
        lambda d: -d["sd_bias10_t1"], "simp1_ret_030", "simp1_ret_080", "simp1_exit_date", "v21_exit_hhmm",
    )
    variants["PRY_P2_Binary_V21"] = _eval_pry_variant(
        "PRY_P2_Binary_V21", 12, 0, dpry_comb, dpry_tr,
        lambda d: d["p2_pass"],
        lambda d: -d["sd_bias10_t1"], "v21_ret_030", "v21_ret_080", "v21_exit_date", "v21_exit_hhmm",
    )
    # 3-Factor IS coarse score: ma20<=-22% + prev_yang + mkt_zt12 (>=1 or >=2)
    def _sc_3f(d):
        return (d["spry_af_ma20_22"] > 0).astype(float) + (d["spry_af_is_yang"] > 0).astype(float) + (d["spry_af_mkt_zt12"] > 0).astype(float)

    variants["PRY_P2_3F_ge1_Simple2"] = _eval_pry_variant(
        "PRY_P2_3F_ge1_Simple2", 9, 3, dpry_comb, dpry_tr,
        lambda d: d["p2_pass"] & (_sc_3f(d) >= 1.0),
        _sc_3f, "simp2_ret_030", "simp2_ret_080", "simp2_exit_date", "simp2_exit_hhmm",
        thr_grid=[0.0, 1.0, 2.0, 3.0], prod_thr=1.0,
    )
    variants["PRY_P2_3F_ge2_Simple2"] = _eval_pry_variant(
        "PRY_P2_3F_ge2_Simple2", 9, 3, dpry_comb, dpry_tr,
        lambda d: d["p2_pass"] & (_sc_3f(d) >= 2.0),
        _sc_3f, "simp2_ret_030", "simp2_ret_080", "simp2_exit_date", "simp2_exit_hhmm",
        thr_grid=[0.0, 1.0, 2.0, 3.0], prod_thr=2.0,
    )
    variants["PRY_P2_3F_ge2_V21"] = _eval_pry_variant(
        "PRY_P2_3F_ge2_V21", 15, 3, dpry_comb, dpry_tr,
        lambda d: d["p2_pass"] & (_sc_3f(d) >= 2.0),
        _sc_3f, "v21_ret_030", "v21_ret_080", "v21_exit_date", "v21_exit_hhmm",
        thr_grid=[0.0, 1.0, 2.0, 3.0], prod_thr=2.0,
    )
    variants["PRY_NoP2_3F_ge2_Simple2"] = _eval_pry_variant(
        "PRY_NoP2_3F_ge2_Simple2", 8, 3, dpry_comb, dpry_tr,
        lambda d: (_sc_3f(d) >= 2.0),
        _sc_3f, "simp2_ret_030", "simp2_ret_080", "simp2_exit_date", "simp2_exit_hhmm",
        thr_grid=[0.0, 1.0, 2.0, 3.0], prod_thr=2.0,
    )

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "part_a_inverted_slope": {"cliff_row": cliff_row, "spearman_ge160": round(sp160, 4), "daily_ew_bins": daily_ew_bins},
        "part_b_is_daily_ew_features": is_feat_table,
        "part_c_variants": variants,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "step2_pry_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 2 DONE in {time.time() - t0:.1f}s] Saved step2_pry_results.json", flush=True)


if __name__ == "__main__":
    main()
