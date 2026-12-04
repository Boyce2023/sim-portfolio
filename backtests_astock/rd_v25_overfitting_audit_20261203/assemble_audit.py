#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
assemble_audit.py — Master Assembler integrating Part 1 (Alpha vs Beta + Fangong Base),
Part 2 (True Future Replay & PnL), Part 3 (DOF/Cliffs/Decay + post-RD049 cliffs),
Part 4 (Bootstrap + CUSUM state), and Part 5 (Traffic Lights) into summary.json.
Zero yfinance (D12). Read-only on production files.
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
if str(SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly") not in sys.path:
    sys.path.insert(0, str(SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"))
import _v22_engine as v22


def eval_cliff_vec(sc: np.ndarray, rt: np.ndarray, thr_list: list[float], prod_thr: float) -> dict:
    ok = np.isfinite(sc) & np.isfinite(rt)
    sc, rt = sc[ok], rt[ok]
    cum_rows = []
    for t in thr_list:
        m = sc >= t
        r = rt[m]
        cum_rows.append({
            "cutoff": float(t), "is_prod": bool(abs(t - prod_thr) < 1e-6), "n": int(len(r)),
            "wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else None,
            "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None,
            "med_pct": round(float(np.median(r) * 100.0), 2) if len(r) else None,
        })
    bins = [("below_far", -1e9, thr_list[0]), ("just_below", thr_list[0], prod_thr), ("just_above", prod_thr, thr_list[-1]), ("high_tail", thr_list[-1], 1e9)]
    bin_rows = []
    for lbl, lo, hi in bins:
        m = (sc >= lo) & (sc < hi)
        r = rt[m]
        bin_rows.append({"bin": lbl, "range": f"[{lo if lo>-1e8 else '-inf'}, {hi if hi<1e8 else '+inf'})", "n": int(len(r)),
                         "wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else None,
                         "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None})
    sub_m = sc >= thr_list[0]
    corr = float(pd.Series(sc[sub_m]).corr(pd.Series(rt[sub_m]), method="spearman")) if sub_m.sum() >= 10 else None
    return {"cumulative": cum_rows, "bins": bin_rows, "spearman_above_low_cut": round(corr, 4) if corr is not None and np.isfinite(corr) else None}


def run_bootstrap_set(arr: np.ndarray, n_draw: int, block_len: int, n_sim: int, rng: np.random.Generator) -> dict:
    m = len(arr)
    if block_len <= 1:
        idx = rng.integers(0, m, size=(n_sim, n_draw))
        samp = arr[idx]
    else:
        n_blk = (n_draw + block_len - 1) // block_len
        starts = rng.integers(0, max(1, m - block_len + 1), size=(n_sim, n_blk))
        offsets = np.arange(block_len)[None, None, :]
        samp = arr[(starts[:, :, None] + offsets).reshape(n_sim, n_blk * block_len)[:, :n_draw]]
    means = samp.mean(axis=1)
    wrs = (samp > 0).mean(axis=1)
    return {
        "dist_mean_pct": round(float(arr.mean() * 100.0), 2),
        "dist_wr_pct": round(float((arr > 0).mean() * 100.0), 2),
        "n_draw": int(n_draw),
        "p_mean_le_neg10": round(float((means <= -0.010).mean() * 100.0), 2),
        "p_mean_le_00": round(float((means <= 0.000).mean() * 100.0), 2),
        "p_mean_le_05": round(float((means <= 0.005).mean() * 100.0), 2),
        "p_mean_le_10": round(float((means <= 0.010).mean() * 100.0), 2),
        "p_mean_le_15": round(float((means <= 0.015).mean() * 100.0), 2),
        "p_mean_le_20": round(float((means <= 0.020).mean() * 100.0), 2),
        "p_wr_le_50": round(float((wrs <= 0.500001).mean() * 100.0), 2),
        "p_wr_le_40": round(float((wrs <= 0.400001).mean() * 100.0), 2),
        "q05_mean_pct": round(float(np.percentile(means, 5) * 100.0), 2),
        "q10_mean_pct": round(float(np.percentile(means, 10) * 100.0), 2),
        "q50_mean_pct": round(float(np.percentile(means, 50) * 100.0), 2),
    }


def main() -> None:
    t0 = time.time()
    p1 = json.loads((AUDIT_DIR / "part1_alpha_vs_beta.json").read_text(encoding="utf-8"))
    p2_sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    p2_pnl = json.loads((AUDIT_DIR / "part2_true_future_pnl.json").read_text(encoding="utf-8"))
    p3 = json.loads((AUDIT_DIR / "part3_overfit_x_ray.json").read_text(encoding="utf-8"))

    # Load PIT returns & caches
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "mkt", "is_st", "listed_days", "open", "close", "adj_close", "pre_close", "is_yizi", "open_ret"],
    )
    pq = pq[pq["date"] >= "2021-11-01"].sort_values(["code6", "date"]).reset_index(drop=True)
    cal = sorted(pq["date"].unique())
    d2i = {d: i for i, d in enumerate(cal)}
    pq["d_idx"] = pq["date"].map(d2i).astype(np.int32)
    adjf = np.where((pq["close"] > 0) & (pq["adj_close"] > 0), pq["adj_close"] / pq["close"], 1.0)
    pq["adj_open"] = pq["open"] * adjf
    pq["adj_c"] = np.where(pq["adj_close"] > 0, pq["adj_close"], pq["close"])
    g = pq.groupby("code6", sort=False)
    pq["t1_adj_c"] = g["adj_c"].shift(-1)
    pq["t1_d_idx"] = g["d_idx"].shift(-1).fillna(-99).astype(np.int32)
    pq["t5_adj_c"] = g["adj_c"].shift(-5)
    pq["t5_d_idx"] = g["d_idx"].shift(-5).fillna(-99).astype(np.int32)
    pq["ret_o2t1c_030"] = np.where((pq["adj_open"] > 0) & (pq["t1_adj_c"] > 0) & (pq["t1_d_idx"] - pq["d_idx"] <= 5), pq["t1_adj_c"] / pq["adj_open"] - 1.0 - 0.003, np.nan)
    pq["ret_h5_030"] = np.where((pq["adj_open"] > 0) & (pq["t5_adj_c"] > 0) & (pq["t5_d_idx"] - pq["d_idx"] <= 10), pq["t5_adj_c"] / pq["adj_open"] - 1.0 - 0.003, np.nan)
    o2t1c_lu = pq.set_index(["date", "code6"])["ret_o2t1c_030"].to_dict()

    # 1. Fangong Raw Base Pool (20cm non-yizi listed>=30d on 18 T0_TAPE waves)
    w2fg = pd.read_parquet(SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")
    t17_buys = sorted(set(w2fg[w2fg["in_tape17"]]["buy_date"].astype(str).str[:10]) | {"2026-11-30"})
    sub_fg_raw = pq[(pq["mkt"] == "20cm") & (~pq["is_st"]) & (~pq["is_yizi"]) & (pq["open"] > 0) & (pq["open_ret"] < 0.195) & (pq["listed_days"] >= 30) & (pq["date"].isin(t17_buys))].copy()
    fg_raw_stats = {}
    for wn, lo, hi in [
        ("ALL", "2021-11-16", "2026-12-03"), ("E1_IS", "2021-11-16", "2023-12-31"),
        ("E2_VAL", "2024-01-01", "2025-06-30"), ("E3_VAULT", "2025-07-01", "2026-09-30"),
        ("E4_Q4_RECENT", "2026-10-01", "2026-12-03"), ("E4_Q4_PRE", "2026-10-01", "2026-11-16"),
        ("E4_TRUE_FUT", "2026-11-12", "2026-12-03"),
    ]:
        w = sub_fg_raw[sub_fg_raw["date"].between(lo, hi)]
        r5 = w["ret_h5_030"].dropna().to_numpy(float)
        r1 = w["ret_o2t1c_030"].dropna().to_numpy(float)
        fg_raw_stats[wn] = {
            "n_raw": int(len(r1)), "n_days": int(w["date"].nunique()),
            "raw_o2t1c_mean_pct": round(float(r1.mean() * 100.0), 2) if len(r1) else None,
            "raw_h5_mean_pct": round(float(r5.mean() * 100.0), 2) if len(r5) else None,
        }
    p1["raw_base_pool_stats"]["fangong"] = fg_raw_stats

    # 2. Rebuild complete deduplicated standalone & V25.0 slot trades through 2026-12-03
    vp232 = pickle.load(open(SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203/_cache/vp_v232_full.pkl", "rb"))
    st2 = pickle.load(open(SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203/_cache/stage2_trades_030.pkl", "rb"))
    blk = vp232["pools_by_fee"]["030"]
    stand_pre = pd.concat([blk["pool6"], blk["ep45"], blk["fangong"]], ignore_index=True)
    stand_pre["strat_key"] = stand_pre["strategy"].replace({"jiushi": "fangong"})
    stand_pre["code6"] = stand_pre["code6"].astype(str).str.zfill(6)
    stand_pre = stand_pre[stand_pre["buy_date"] <= "2026-11-11"].copy()  # Strict pre-True-Future (<2026-11-12) so 0 overlap!

    # Merge True-Future standalone single-slot triggered trades (2026-11-12 .. 2026-12-03)
    # Apply exact standalone single-slot selection per strategy (matching select_standalone_single_slot)
    tf_raw_all = [r for r in p2_pnl["all_triggered_signals_table"] if not str(r.get("exit_reason", "")).startswith("untriggered")]
    tf_slot_list = []
    for st_k in sorted({r["strategy"] for r in tf_raw_all}):
        c_list = sorted(
            [r for r in tf_raw_all if r["strategy"] == st_k],
            key=lambda x: (str(x["buy_date"]), -float(x["score"]), int(x["buy_hhmm"]), str(x["code6"])),
        )
        c_ed, c_eh = "", 0
        for r_it in c_list:
            bd_i, bh_i = str(r_it["buy_date"])[:10], int(r_it["buy_hhmm"])
            if (not c_ed) or (bd_i > c_ed) or (bd_i == c_ed and bh_i > c_eh):
                tf_slot_list.append(r_it)
                c_ed, c_eh = str(r_it["exit_date"])[:10], int(r_it["exit_hhmm"])
    tf_df = pd.DataFrame(tf_slot_list)
    if not tf_df.empty:
        tf_df["strat_key"] = tf_df["strategy"]
        tf_df["net_ret"] = tf_df["net_ret"] / 100.0
    else:
        tf_df = pd.DataFrame(columns=["buy_date", "code6", "name", "strat_key", "score", "net_ret", "exit_date", "is_open_mtm"])

    # Standalone Alpha vs Raw Base Pool across E1_IS / E2_VAL / E3_VAULT / E4_Q4_PRE / E4_TRUE_FUT / E4_Q4_RECENT
    stand_all = pd.concat([
        stand_pre[["buy_date", "code6", "name", "strat_key", "score", "net_ret", "exit_date"]].assign(is_open_mtm=False),
        tf_df[["buy_date", "code6", "name", "strat_key", "score", "net_ret", "exit_date", "is_open_mtm"]] if not tf_df.empty else pd.DataFrame(),
    ], ignore_index=True)
    # Note for E4_Q4_PRE (2026-10-01..2026-11-16), keep exact pre-cutoff standalone for apples-to-apples comparison
    stand_pre_1116 = pd.concat([blk["pool6"], blk["ep45"], blk["fangong"]], ignore_index=True)
    stand_pre_1116["strat_key"] = stand_pre_1116["strategy"].replace({"jiushi": "fangong"})
    stand_pre_1116["code6"] = stand_pre_1116["code6"].astype(str).str.zfill(6)

    def _o2t1c_val(r) -> float:
        bd = str(r.buy_date)[:10]
        if r.strat_key == "fangong":
            cs = str(r.code6).split("|")
            vals = [o2t1c_lu.get((bd, c.zfill(6)), np.nan) for c in cs]
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else np.nan
        return float(o2t1c_lu.get((bd, str(r.code6).zfill(6)), np.nan))

    stand_all["o2t1c_030"] = [_o2t1c_val(r) for r in stand_all.itertuples(index=False)]
    stand_pre_1116["o2t1c_030"] = [_o2t1c_val(r) for r in stand_pre_1116.itertuples(index=False)]

    alpha_table = {}
    for st in ["1to2", "2to3", "3to4", "4to5", "pry", "20cm", "high", "fangong"]:
        ep_res = {}
        for wn, df_src, lo, hi in [
            ("ALL_TO_1203", stand_all, "2021-11-16", "2026-12-03"),
            ("E1_IS", stand_all, "2021-11-16", "2023-12-31"),
            ("E2_VAL", stand_all, "2024-01-01", "2025-06-30"),
            ("E3_VAULT", stand_all, "2025-07-01", "2026-09-30"),
            ("E4_Q4_PRE", stand_pre_1116, "2026-10-01", "2026-11-16"),
            ("E4_TRUE_FUT", stand_all, "2026-11-12", "2026-12-03"),
            ("E4_POST_1117", stand_all, "2026-11-17", "2026-12-03"),
            ("E4_Q4_RECENT", stand_all, "2026-10-01", "2026-12-03"),
        ]:
            w = df_src[(df_src["strat_key"] == st) & df_src["buy_date"].between(lo, hi)]
            rn = w["net_ret"].to_numpy(float)
            r1 = w["o2t1c_030"].dropna().to_numpy(float)
            raw_k = "ALL" if wn == "ALL_TO_1203" else ("E4_TRUE_FUT" if wn == "E4_POST_1117" else wn)
            rw = p1["raw_base_pool_stats"][st][raw_k]
            raw_m = rw["raw_h5_mean_pct"] if (st == "fangong" and rw.get("raw_h5_mean_pct") is not None) else rw["raw_o2t1c_mean_pct"]
            ep_res[wn] = {
                "n": int(len(rn)),
                "strat_net_mean_pct": round(float(rn.mean() * 100.0), 2) if len(rn) else None,
                "strat_net_wr_pct": round(float((rn > 0).mean() * 100.0), 2) if len(rn) else None,
                "strat_o2t1c_mean_pct": round(float(r1.mean() * 100.0), 2) if len(r1) else None,
                "raw_base_mean_pct": raw_m,
                "raw_o2t1c_mean_pct": rw["raw_o2t1c_mean_pct"],
                "alpha_total_pp": round(float(rn.mean() * 100.0) - raw_m, 2) if (len(rn) and raw_m is not None) else None,
                "alpha_selection_pp": round(float(r1.mean() * 100.0) - rw["raw_o2t1c_mean_pct"], 2) if (len(r1) and rw["raw_o2t1c_mean_pct"] is not None) else None,
            }
        alpha_table[st] = ep_res

    # Combined V25.0 Single-Slot Portfolio seamlessly extended through 2026-12-03
    v25_pre = st2["00_V232_Base"].copy()
    v25_pre["strat_key"] = v25_pre["strategy"].replace({"jiushi": "fangong"})
    tf_slot_rows = p2_pnl["slot_seamless_from_nov11"]["trades"]
    tf_slot_df = pd.DataFrame(tf_slot_rows)
    if not tf_slot_df.empty:
        tf_slot_df["strat_key"] = tf_slot_df["strategy"]
        tf_slot_df["net_ret"] = tf_slot_df["net_ret"] / 100.0
    v25_comb = pd.concat([
        v25_pre[["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name", "strat_key", "score", "net_ret"]].assign(is_open_mtm=False),
        tf_slot_df[["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name", "strat_key", "score", "net_ret", "is_open_mtm"]] if not tf_slot_df.empty else pd.DataFrame(),
    ], ignore_index=True).sort_values("buy_date").reset_index(drop=True)

    # Matched raw base pool weighted by V25.0 executed strategy mix per epoch
    v25_comb["epoch"] = np.where(v25_comb["buy_date"] <= "2023-12-31", "E1_IS",
                        np.where(v25_comb["buy_date"] <= "2025-06-30", "E2_VAL",
                        np.where(v25_comb["buy_date"] <= "2026-09-30", "E3_VAULT", "E4_Q4_RECENT")))
    def _raw_beta_for(sk: str, ep_k: str):
        rw_s = p1["raw_base_pool_stats"][sk][ep_k]
        if sk == "fangong" and rw_s.get("raw_h5_mean_pct") is not None:
            return rw_s["raw_h5_mean_pct"]
        return rw_s.get("raw_o2t1c_mean_pct")

    port_epochs = {}
    for wn, lo, hi, closed_only in [
        ("ALL_TO_1203", "2021-11-16", "2026-12-03", False),
        ("E1_IS", "2021-11-16", "2023-12-31", False),
        ("E2_VAL", "2024-01-01", "2025-06-30", False),
        ("E3_VAULT", "2025-07-01", "2026-09-30", False),
        ("E4_Q4_PRE", "2026-10-01", "2026-11-16", False),
        ("E4_TRUE_FUT_SEAM", "2026-11-12", "2026-12-03", False),
        ("E4_TRUE_FUT_SEAM_CLOSED", "2026-11-12", "2026-12-03", True),
        ("E4_Q4_RECENT", "2026-10-01", "2026-12-03", False),
        ("E4_Q4_RECENT_CLOSED", "2026-10-01", "2026-12-03", True),
    ]:
        w = v25_comb[v25_comb["buy_date"].between(lo, hi)]
        if closed_only:
            w = w[~w["is_open_mtm"]]
        r = w["net_ret"].to_numpy(float)
        ep_k = "ALL" if wn == "ALL_TO_1203" else ("E4_TRUE_FUT" if wn.startswith("E4_TRUE_FUT") else ("E4_Q4_RECENT" if wn.startswith("E4_Q4_RECENT") else wn))
        raw_matched = [_raw_beta_for(sk, ep_k) for sk in w["strat_key"] if _raw_beta_for(sk, ep_k) is not None]
        port_epochs[wn] = {
            "n": int(len(r)),
            "n_closed": int((~w["is_open_mtm"]).sum()),
            "n_open_mtm": int(w["is_open_mtm"].sum()),
            "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None,
            "wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else None,
            "med_pct": round(float(np.median(r) * 100.0), 2) if len(r) else None,
            "comp_mult": round(float(np.prod(1.0 + r)), 4) if len(r) else 1.0,
            "matched_raw_beta_pct": round(float(np.mean(raw_matched)), 2) if raw_matched else None,
            "portfolio_alpha_pp": round(float(r.mean() * 100.0) - float(np.mean(raw_matched)), 2) if (len(r) and raw_matched) else None,
        }

    # Same-day 0925 rotation sensitivity (matches real broker 603206 -> 600722)
    rot_df = pd.DataFrame(p2_pnl["slot_seamless_rot0925"]["trades"])
    if not rot_df.empty:
        r_rot = rot_df["net_ret"].to_numpy(float) / 100.0
        r_rot_cl = rot_df[~rot_df["is_open_mtm"]]["net_ret"].to_numpy(float) / 100.0
        port_epochs["E4_TRUE_FUT_ROT0925"] = {
            "n": int(len(r_rot)), "n_closed": int(len(r_rot_cl)), "n_open_mtm": int(rot_df["is_open_mtm"].sum()),
            "mean_pct": round(float(r_rot.mean() * 100.0), 2), "wr_pct": round(float((r_rot > 0).mean() * 100.0), 2),
            "closed_mean_pct": round(float(r_rot_cl.mean() * 100.0), 2), "closed_wr_pct": round(float((r_rot_cl > 0).mean() * 100.0), 2),
        }

    # 3. Post-RD049+P2 score cliffs for 3to4, 2to3, pry
    rd38 = pickle.load(open(SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl", "rb"))
    reg = pd.read_parquet(f"{v22.RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = v22.cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(SIM / "backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_v22 = v22.apply_v22_modifications(rd38, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    for st, vkey, thr_list, pthr in [("3to4", "m4_4way_bl15", [88, 89, 90, 91, 92], 90), ("2to3", "m2_pair_cold45_d15", [88, 89, 90, 91, 92], 90), ("pry", "m1_skip_cold50", [160, 163, 165, 167, 170], 165)]:
        df_c = c_v22["pools_ext"][st]
        vc_c = c_v22["other5_variants"][st][vkey]
        mk_c = vc_c["mask"] if vc_c["mask"] is not None else np.ones(len(df_c), dtype=bool)
        ok_c = df_c["can_buy_hygiene"].fillna(True).to_numpy(bool) & mk_c & df_c["buy_date"].between("2021-11-16", "2026-11-16").to_numpy(bool)
        p3["scorecard"][st]["cliff_post_rd049_p2"] = eval_cliff_vec(vc_c["score"][ok_c], df_c["net_ret_030"].to_numpy(float)[ok_c], thr_list, pthr)

    # Also add True-Future bucket to each strategy in Part 3 scorecard
    for st in p3["scorecard"]:
        sub_tf = stand_all[(stand_all["strat_key"] == st) & (stand_all["buy_date"] >= "2026-11-12")]
        r_tf = sub_tf["net_ret"].to_numpy(float)
        p3["scorecard"][st]["by_period"]["TRUE_FUT_1112_1203"] = {
            "n": int(len(r_tf)),
            "wr_pct": round(float((r_tf > 0).mean() * 100.0), 2) if len(r_tf) else None,
            "mean_pct": round(float(r_tf.mean() * 100.0), 2) if len(r_tf) else None,
            "med_pct": round(float(np.median(r_tf) * 100.0), 2) if len(r_tf) else None,
        }
        p3["scorecard"][st]["n_standalone_to_1203"] = int(len(stand_all[stand_all["strat_key"] == st]))
        p3["scorecard"][st]["n_slot_to_1203"] = int(len(v25_comb[v25_comb["strat_key"] == st]))

    # 4. Extended Bootstrap (10-trade benchmark AND actual N_obs Q4_RECENT trades) + Live CUSUM S_t check
    r_full = v25_pre.sort_values("buy_date")["net_ret"].to_numpy(float)
    r_oos = v25_pre[v25_pre["buy_date"] >= "2025-01-01"].sort_values("buy_date")["net_ret"].to_numpy(float)
    r_is = v25_pre[v25_pre["buy_date"] <= "2024-12-31"].sort_values("buy_date")["net_ret"].to_numpy(float)
    r_cons_mult = 0.50 * r_oos
    r_cons_shift = r_oos - 0.50 * float(r_oos.mean())
    rng = np.random.default_rng(20261203)
    q4_comb_df = v25_comb[v25_comb["buy_date"] >= "2026-10-01"]
    n_q4_comb = len(q4_comb_df)
    boot_ext = {
        "draw_10": {
            "oos_block3": run_bootstrap_set(r_oos, 10, 3, 20000, rng),
            "oos_iid": run_bootstrap_set(r_oos, 10, 1, 20000, rng),
            "full5y_block3": run_bootstrap_set(r_full, 10, 3, 20000, rng),
            "is_block3": run_bootstrap_set(r_is, 10, 3, 20000, rng),
            "cons_mult_05x_block3": run_bootstrap_set(r_cons_mult, 10, 3, 20000, rng),
            "cons_shift_half_block3": run_bootstrap_set(r_cons_shift, 10, 3, 20000, rng),
        },
        f"draw_{n_q4_comb}_actual_q4_comb": {
            "n_obs": int(n_q4_comb),
            "obs_mean_pct": round(float(q4_comb_df["net_ret"].mean() * 100.0), 2),
            "obs_wr_pct": round(float((q4_comb_df["net_ret"] > 0).mean() * 100.0), 2),
            "oos_block3": run_bootstrap_set(r_oos, n_q4_comb, 3, 20000, rng),
            "full5y_block3": run_bootstrap_set(r_full, n_q4_comb, 3, 20000, rng),
            "cons_mult_05x_block3": run_bootstrap_set(r_cons_mult, n_q4_comb, 3, 20000, rng),
            "cons_shift_half_block3": run_bootstrap_set(r_cons_shift, n_q4_comb, 3, 20000, rng),
        },
    }

    # CUSUM S_t trajectory on V25.0 combined slot-1 (calibrated k_ref = 0.5 * mu1)
    r_all_seq = v25_comb["net_ret"].to_numpy(float)
    mu_5y = float(r_full.mean())
    k_ref = 0.5 * mu_5y
    s_cur, s_max_pre, s_pre1111 = 0.0, 0.0, 0.0
    n_pre = len(v25_pre)
    for idx_i, rv in enumerate(r_all_seq):
        s_cur = max(0.0, s_cur + k_ref - float(rv))
        if idx_i < n_pre:
            s_max_pre = max(s_max_pre, s_cur)
        if idx_i == n_pre - 1:
            s_pre1111 = s_cur
    # Last 20 rolling mean / WR
    r_last20 = r_all_seq[-20:]
    max_consec_loss_recent = 0
    cur_cl = 0
    for rv in r_all_seq[-30:]:
        cur_cl = (cur_cl + 1) if rv <= 0 else 0
        max_consec_loss_recent = max(max_consec_loss_recent, cur_cl)

    cusum_state = {
        "n_total": int(len(r_all_seq)),
        "k_ref_pct": round(k_ref * 100.0, 2),
        "s_t_asof_1111_pct": round(s_pre1111 * 100.0, 2),
        "s_t_asof_1203_pct": round(s_cur * 100.0, 2),
        "red_alarm_threshold_pct": 162.5,
        "last20_mean_pct": round(float(r_last20.mean() * 100.0), 2),
        "last20_wr_pct": round(float((r_last20 > 0).mean() * 100.0), 2),
        "last20_yellow_red_mean": "-1.14% / -2.15%",
        "last20_yellow_red_wr": "35.0% / 30.0%",
        "max_consec_loss_last30": int(max_consec_loss_recent),
        "consec_loss_tail": int(cur_cl),
    }

    # 5. Concrete Traffic Lights & Hardening Recommendations (0 GREEN / 6 YELLOW / 2 RED)
    verdicts = {
        "1to2": {"light": "YELLOW", "n_dof": 1.44, "rationale": "Smooth score monotonicity (Spearman +0.2684), OOS/IS 2.33x, positive True-Future (+2.13% 2t: 603206 -6.01%, 600520 +10.28%); YELLOW for bloated 64 DOF (15 V19/V20 overlays + 29 base rules, N/DOF=1.44)."},
        "2to3": {"light": "YELLOW", "n_dof": 2.29, "rationale": "OOS/IS 1.43x, True-Future 3t +2.55% incl. 603711 -4.54% MTM (2 closed +6.09%: 002748 -5.39%, 600722 +17.57% / live +10.38%); YELLOW for 10 causal ML pair rules creating a +4.17pp step cliff at score=90 (+0.19% [88,90) -> +4.36% [90,92))."},
        "3to4": {"light": "YELLOW", "n_dof": 1.49, "rationale": "Monotonic slope post-RD049+P2 (+10.53% -> +12.43% across 88..92), OOS/IS 1.26x, 0 True-Future triggers (stayed sidelined cleanly); YELLOW for 49 DOF (5 4-way rules + 12 exit/risk7 rules -> N/DOF=1.49) and ex3 tail drop (+12.69% -> +8.26%)."},
        "4to5": {"light": "YELLOW", "n_dof": 1.32, "rationale": "Low 28 DOF, monotonic score slope (+6.48% -> +9.74%), OOS/IS 2.11x, True-Future 002579 +25.59% standalone (crowded out in slot-1); YELLOW for tiny N=37 (slot=14, N/DOF=1.32), missing CUSUM row in Spec §10, and 11-12 603366 proxy-vs-prod drift (-10.90% in ep45 vs rejected at 109<114 in prod)."},
        "20cm": {"light": "RED", "n_dof": 2.64, "rationale": "OOS/IS degraded 0.745x (IS +5.77% -> OOS +4.30%), carries 28 black-box causal ML rules (stack_c50_avg, 59 DOF), 2026Q4_PRE suffered total alpha collapse (-2.81% vs raw -2.78%, selection alpha -1.22pp), and True-Future stalled 12 consecutive days before 12-03."},
        "high": {"light": "YELLOW", "n_dof": 0.95, "rationale": "Highest WR (77.8%), smallest ex3 tail drop (+7.68% -> +6.41%), OOS/IS 1.70x, Q4_PRE +10.09% (+14.06pp vs raw); YELLOW purely for severe low-N (N=36, slot=21 vs 38 DOF -> N/DOF=0.95, flat Spearman -0.008 above 86)."},
        "pry": {"light": "RED", "n_dof": 0.41, "rationale": "CRITICAL RED: Only 11 post-P2 standalone trades (slot=4) in 5Y vs 27 DOF (N/DOF=0.41), negative post-RD049+P2 score monotonicity (Spearman -0.123: [160,165) +12.14% > >=170 +8.31%); 11-27 603358 won +14.02% but statistical power is near zero."},
        "fangong": {"light": "YELLOW", "n_dof": 0.71, "rationale": "Structurally cleanest design (zero ML, Top1_3 +12.82% > Rank4_6 +8.14% > All_Gate0 +4.70%, 11-30 True-Future live +3.64% MTM); still flagged YELLOW because 17 waves / 24 DOF = 0.71 (0.75 incl. 11-30) and OOS/IS = 0.60x (+12.42% -> +7.45% on 3 waves)."},
    }

    master = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "part1_alpha_vs_beta": {
            "raw_base_pool_stats": p1["raw_base_pool_stats"],
            "standalone_alpha_vs_raw": alpha_table,
            "v25_portfolio_epochs": port_epochs,
        },
        "part2_true_future": {
            "days_replayed": len(p2_sig),
            "window": f"{p2_sig[0]['buy_date']} .. {p2_sig[-1]['buy_date']}",
            "pnl_detail": p2_pnl,
            "daily_signals": p2_sig,
        },
        "part3_overfit_scorecard": p3["scorecard"],
        "part4_bootstrap_and_cusum": {
            "bootstrap": boot_ext,
            "cusum_state": cusum_state,
        },
        "part5_verdicts": verdicts,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_p = AUDIT_DIR / "summary.json"
    out_p.write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ASSEMBLE DONE] Wrote {out_p} ({out_p.stat().st_size/1024:.1f} KB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
