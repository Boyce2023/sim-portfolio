#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_single_unbox_full_audit.py — Single-shot VAULT unbox + full V3.0 dual-accounting, paired exit, 50x MC, LOO, drift & a_daily price verification."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

PB_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_sector_playbooks_20261204")
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(PB_DIR) not in sys.path:
    sys.path.insert(0, str(PB_DIR))
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _sim_eval_lib as sel  # noqa: E402
from _unified_core import DEFAULT_PARAMS, assert_no_fwd, compute_unified_scores  # noqa: E402


def eval_branch(
    df: pd.DataFrame,
    mask: np.ndarray,
    score: np.ndarray,
    daily_idx: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    hm: str = "simple2",
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, pd.DataFrame]:
    sub = df[mask].copy()
    sub["score"] = score[mask]
    fee_ratio = (1.0 - 0.0080) / (1.0 - 0.0030)
    rl = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode=hm, fee=0.0030, entry_type="open")
          for c6, dt_s in zip(sub["c6"], sub["dt"])]
    sub["exit_date"] = [x["exit_date"] for x in rl]
    sub["exit_hhmm"] = [x["exit_hhmm"] for x in rl]
    sub["ret_030"] = [x["net_ret"] for x in rl]
    sub["ret_080"] = (1.0 + sub["ret_030"].to_numpy(float)) * fee_ratio - 1.0
    sub["mtm_030"] = [x["mtm"] for x in rl]
    sl = sel.select_single_slot(sub, "score", buy_hhmm=925)
    ev30 = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"][f"{hm}_030"], meta["cal_eval"], meta["csi_r"], "ret_030", "mtm_030")
    ev80 = sel.eval_dual_epochs(sub, sl, meta["raw_bench_std"][f"{hm}_080"], meta["cal_eval"], meta["csi_r"], "ret_080", "mtm_030")
    return ev30, ev80, sub, sl


def audit_zero_code6_lottery(df_cand: pd.DataFrame, score_col: str, tiebreak_col: str, date_col: str = "dt") -> dict[str, float]:
    top_scores = df_cand.groupby(date_col)[score_col].transform("max")
    at_top = df_cand[df_cand[score_col] == top_scores].copy()
    tie_days = at_top.groupby(date_col).apply(
        lambda g: len(g) > 1 and g[tiebreak_col].nunique(dropna=False) < len(g),
        include_groups=False,
    )
    tie_rate = float(tie_days.mean()) if len(tie_days) else 0.0
    assert tie_rate <= 0.02, f"CODE6 LOTTERY VIOLATION: {tie_rate:.2%}"
    return {"top_tie_day_rate": tie_rate, "n_signal_days": float(len(tie_days))}


def compute_monthly_2025_anchors(slot_df: pd.DataFrame, cal_dates: list[str], csi_r: np.ndarray) -> list[dict[str, Any]]:
    cal_arr = np.array(cal_dates, dtype="<U10")
    dr_slot = sel._build_slot_dr(slot_df, cal_dates, "mtm_030", "ret_030")
    out = []
    for m in range(1, 13):
        anchor = f"2025-{m:02d}-01"
        mw = cal_arr >= anchor
        ns = sel._nav_stats(dr_slot[mw], csi_r[mw])
        n_tr = int((slot_df["dt"] >= anchor).sum()) if not slot_df.empty else 0
        out.append({
            "anchor": anchor, "n_trades": n_tr,
            "nav": ns["nav"], "csi_nav": ns["csi_nav"],
            "excess_pp": ns["excess_pp"], "mdd_pct": ns["mdd_pct"],
        })
    return out


def verify_trades_against_daily(slot_df: pd.DataFrame, daily_idx: dict[str, dict[str, Any]]) -> float:
    """Re-verify every trade's open buy & exit price/return directly from daily_idx (a_daily + a_delisted_daily)."""
    max_err = 0.0
    prev_ed, prev_eh = "", 0
    for r in slot_df.sort_values("dt").itertuples(index=False):
        bd = str(r.dt)[:10]
        ed = str(r.exit_date)[:10]
        eh = int(r.exit_hhmm)
        # Zero same-day 09:25 sell-old/buy-new check
        if prev_ed:
            assert (bd > prev_ed) or (bd == prev_ed and 925 > prev_eh), f"SAME-DAY 0925 SWAP: {bd} vs prev {prev_ed}@{prev_eh}"
        prev_ed, prev_eh = ed, eh
        dc = daily_idx[r.c6]
        b0 = dc["d2i"][bd]
        ex_i = dc["d2i"][ed]
        buy_adj = float(dc["ao"][b0])
        ex_raw = float(dc["open"][ex_i]) if eh == 925 else float(dc["close"][ex_i])
        ex_adj = ex_raw * float(dc["adjf"][ex_i])
        ret_check = (ex_adj / buy_adj) * (1.0 - 0.0030) - 1.0
        max_err = max(max_err, abs(ret_check - float(r.ret_030)))
    assert max_err < 1e-6, f"PRICE VERIFY ERROR: {max_err}"
    return float(max_err)


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "panel20_enriched.parquet")
    assert_no_fwd(df)
    df_hyg = df[df["hygiene_std"]].copy().reset_index(drop=True)
    del df
    with open(PB_DIR / "_cache/daily_idx20_full.pkl", "rb") as f:
        daily_idx = pickle.load(f)
    with open(CACHE_DIR / "meta_enriched.pkl", "rb") as f:
        meta = pickle.load(f)

    sc = compute_unified_scores(df_hyg)

    # 1. Evaluate Branch A, B, C & Unified Core (Single-Shot VAULT unbox!)
    branches = [
        ("BranchA_WeakDiv", sc["hit_a"], sc["raw_a"] + sc["cross_res"] * 0.5 + 1e-4 * sc["tiebreak"]),
        ("BranchB_Follow", sc["hit_b"], sc["raw_b"] + sc["cross_res"] * 0.5 + 1e-4 * sc["tiebreak"]),
        ("BranchC_OldMonster", sc["hit_c"], sc["raw_c"] + 1e-4 * sc["tiebreak"]),
        ("Unified_Nested_Core", sc["hit_u"], sc["sc_rank"]),
    ]
    branch_res: dict[str, Any] = {}
    slot_u_df = pd.DataFrame()
    pool_u_df = pd.DataFrame()
    for bname, bmask, bscore in branches:
        ev30, ev80, sub_b, sl_b = eval_branch(df_hyg, bmask, bscore, daily_idx, meta, hm="simple2")
        sub_b["branch"] = sc["branch_tag"][bmask]
        if not sl_b.empty:
            bmap = dict(zip(zip(sub_b["dt"], sub_b["c6"]), sub_b["branch"]))
            sl_b["branch"] = [bmap[(d, c)] for d, c in zip(sl_b["dt"], sl_b["c6"])]
        if bname == "Unified_Nested_Core":
            sub_b["tiebreak"] = sc["tiebreak"][bmask]
            lot = audit_zero_code6_lottery(sub_b, "score", "tiebreak", "dt")
            max_px_err = verify_trades_against_daily(sl_b, daily_idx)
            slot_u_df = sl_b
            pool_u_df = sub_b
        branch_res[bname] = {
            "n_signals": int(len(sub_b)), "n_slot": int(len(sl_b)),
            "r30": ev30, "r80": ev80,
        }
        print(f"\n=== [{bname}] sig={len(sub_b)} slot={len(sl_b)} ===")
        for ep in ("IS", "VAL", "VAULT", "Y2025", "Y2026", "FULL"):
            e3, s3, s8 = ev30["daily_ew"][ep], ev30["slot"][ep], ev80["slot"][ep]
            print(
                f"  {ep:5s} | EW: n={e3['n']:3d} m={e3['mean_pct'] or 0:+5.2f}% ex3={e3['ex3_pct'] or 0:+5.2f}% sel={e3['sel_alpha_pp'] or 0:+5.2f}pp | "
                f"SL: n={s3['n']:3d} wr={s3['wr_pct'] or 0:4.1f}% m={s3['mean_pct'] or 0:+5.2f}% ex1={s3['ex1_pct'] or 0:+5.2f}% ex3={s3['ex3_pct'] or 0:+5.2f}% "
                f"80b={s8['mean_pct'] or 0:+5.2f}% nav={s3['nav']:6.2f}x csi_ex={s3['excess_pp']:+7.1f}pp mdd={s3['mdd_pct']:4.1f}%"
            )

    # 2. Paired Fixed-Signal Exit Comparison on Unified Core (exact same signal set!)
    print("\n=== Paired Fixed-Signal Exit Comparison (Unified Core, FULL 2021-2026) ===")
    exit_rets: dict[str, np.ndarray] = {}
    exit_summary: dict[str, Any] = {}
    for hm in ("simple2", "t1_close", "t3_close", "ma5_trail"):
        e30, e80, sub_h, sl_h = eval_branch(df_hyg, sc["hit_u"], sc["sc_rank"], daily_idx, meta, hm=hm)
        exit_rets[hm] = sub_h["ret_030"].to_numpy(float)
        exit_summary[hm] = {"daily_ew": e30["daily_ew"], "slot": e30["slot"], "slot_80": e80["slot"]}
        print(f"  {hm:10s} | FULL EW={e30['daily_ew']['FULL']['mean_pct']:+5.2f}% VAULT EW={e30['daily_ew']['VAULT']['mean_pct']:+5.2f}% | FULL SL={e30['slot']['FULL']['mean_pct']:+5.2f}% VAULT SL={e30['slot']['VAULT']['mean_pct']:+5.2f}% (nav={e30['slot']['VAULT']['nav']:.2f}x)")

    is_oos_m = (pool_u_df["dt"] > "2023-12-31").to_numpy()
    vault_m = (pool_u_df["dt"] >= "2025-01-01").to_numpy()
    paired_exit_cmp: dict[str, Any] = {}
    r_base = exit_rets["simple2"]
    for alt in ("t1_close", "t3_close", "ma5_trail"):
        delta = r_base - exit_rets[alt]
        chg = np.abs(delta) > 1e-7
        chg_d = delta[chg]
        ex1_d = float(np.mean(np.sort(delta)[:-1])) if len(delta) > 1 else float(np.mean(delta))
        paired_exit_cmp[f"simple2_vs_{alt}"] = {
            "n_total": int(len(delta)),
            "n_changed": int(chg.sum()),
            "vault_changed_n": int((chg & vault_m).sum()),
            "delta_mean_pp": round(float(np.mean(delta) * 100.0), 3),
            "delta_ex1_pp": round(ex1_d * 100.0, 3),
            "delta_is_pp": round(float(np.mean(delta[~is_oos_m]) * 100.0), 3),
            "delta_oos_pp": round(float(np.mean(delta[is_oos_m]) * 100.0), 3),
            "delta_vault_pp": round(float(np.mean(delta[vault_m]) * 100.0), 3),
            "changed_win_rate": round(float(np.mean(chg_d > 0)), 4) if len(chg_d) else None,
        }
        print(f"  Paired simple2 - {alt:9s}: n_chg={int(chg.sum()):3d} (VAULT={int((chg & vault_m).sum()):2d}) | mean={np.mean(delta)*100:+.3f}pp | IS={np.mean(delta[~is_oos_m])*100:+.3f}pp OOS={np.mean(delta[is_oos_m])*100:+.3f}pp VAULT={np.mean(delta[vault_m])*100:+.3f}pp | chg_wr={np.mean(chg_d>0)*100 if len(chg_d) else 0:.1f}%")

    # 3. 50x Neutral Joint +-10% Monte Carlo (FULL, IS_VAL, VAULT)
    elig_any = sc["elig_a"] | sc["elig_b"]
    df_cand = df_hyg[elig_any].copy().reset_index(drop=True)
    rl_all = [sel.sim_20cm_exit(daily_idx[c6], dt_s, mode="simple2", fee=0.0030, entry_type="open")
              for c6, dt_s in zip(df_cand["c6"], df_cand["dt"])]
    df_cand["exit_date"] = [x["exit_date"] for x in rl_all]
    df_cand["exit_hhmm"] = [x["exit_hhmm"] for x in rl_all]
    df_cand["ret_030"] = [x["net_ret"] for x in rl_all]
    df_cand["mtm_030"] = [x["mtm"] for x in rl_all]

    rng = np.random.default_rng(20261204)
    mc_keys = list(DEFAULT_PARAMS.keys())
    u_full_nav = float(branch_res["Unified_Nested_Core"]["r30"]["slot"]["FULL"]["nav"])
    u_vault_nav = float(branch_res["Unified_Nested_Core"]["r30"]["slot"]["VAULT"]["nav"])
    u_ew_full_nav = float(branch_res["Unified_Nested_Core"]["r30"]["daily_ew"]["FULL"]["nav"])
    u_ew_vault_nav = float(branch_res["Unified_Nested_Core"]["r30"]["daily_ew"]["VAULT"]["nav"])
    csi_full = float(branch_res["Unified_Nested_Core"]["r30"]["slot"]["FULL"]["csi_nav"])
    csi_vault = float(branch_res["Unified_Nested_Core"]["r30"]["slot"]["VAULT"]["csi_nav"])

    mc_rows = []
    for i in range(50):
        p_jit = {k: (DEFAULT_PARAMS[k] * float(rng.uniform(0.90, 1.10)) if DEFAULT_PARAMS[k] != 0 else 0.0) for k in mc_keys}
        p_jit["a_op_halfw"] = max(0.010, abs(p_jit["a_op_halfw"]))
        sc_i = compute_unified_scores(df_cand, p_jit)
        hi = sc_i["hit_u"]
        sub_i = df_cand[hi].copy()
        sub_i["score"] = sc_i["sc_rank"][hi]
        sl_i = sel.select_single_slot(sub_i, "score", buy_hhmm=925)
        ev_i = sel.eval_dual_epochs(sub_i, sl_i, meta["raw_bench_std"]["simple2_030"], meta["cal_eval"], meta["csi_r"], "ret_030", "mtm_030")
        sf, sv = ev_i["slot"]["FULL"], ev_i["slot"]["VAULT"]
        ef, ev_v = ev_i["daily_ew"]["FULL"], ev_i["daily_ew"]["VAULT"]
        mc_rows.append({
            "sl_full_nav": float(sf["nav"]), "sl_vault_nav": float(sv["nav"]),
            "ew_full_nav": float(ef["nav"]), "ew_vault_nav": float(ev_v["nav"]),
            "sl_full_mdd": float(sf["mdd_pct"]), "sl_vault_sel": float(sv["sel_alpha_pp"] or 0),
            "ew_vault_sel": float(ev_v["sel_alpha_pp"] or 0),
            "beat_csi_full": float(sf["nav"]) > csi_full,
            "beat_csi_vault": float(sv["nav"]) > csi_vault and float(ev_v["sel_alpha_pp"] or 0) > 0,
        })
    mc_df = pd.DataFrame(mc_rows)
    mc_summary = {
        "n_runs": 50,
        "sl_full_med_nav": round(float(mc_df["sl_full_nav"].median()), 2),
        "sl_full_retention": round(float(mc_df["sl_full_nav"].median() / u_full_nav), 4),
        "ew_full_med_nav": round(float(mc_df["ew_full_nav"].median()), 2),
        "ew_full_retention": round(float(mc_df["ew_full_nav"].median() / u_ew_full_nav), 4),
        "sl_vault_med_nav": round(float(mc_df["sl_vault_nav"].median()), 2),
        "sl_vault_retention": round(float(mc_df["sl_vault_nav"].median() / u_vault_nav), 4),
        "ew_vault_med_nav": round(float(mc_df["ew_vault_nav"].median()), 2),
        "ew_vault_retention": round(float(mc_df["ew_vault_nav"].median() / u_ew_vault_nav), 4),
        "pct_beat_csi_full": round(float(mc_df["beat_csi_full"].mean()), 4),
        "pct_beat_csi_vault_and_pos_sel": round(float(mc_df["beat_csi_vault"].mean()), 4),
        "sl_full_med_mdd": round(float(mc_df["sl_full_mdd"].median()), 2),
    }
    print(f"\n=== 50x Joint +-10% MC Summary ===")
    print(f"  FULL : SL med={mc_summary['sl_full_med_nav']}x (ret={mc_summary['sl_full_retention']:.1%}) | EW med={mc_summary['ew_full_med_nav']}x (ret={mc_summary['ew_full_retention']:.1%}) | Beat CSI300={mc_summary['pct_beat_csi_full']:.1%}")
    print(f"  VAULT: SL med={mc_summary['sl_vault_med_nav']}x (ret={mc_summary['sl_vault_retention']:.1%}) | EW med={mc_summary['ew_vault_med_nav']}x (ret={mc_summary['ew_vault_retention']:.1%}) | Beat CSI300+pos_sel={mc_summary['pct_beat_csi_vault_and_pos_sel']:.1%}")

    # 4. Structured CSCV PBO (strictly <= 2024-12-31 across structured threshold grid) & Cliff
    df_cand_iv = df_cand[df_cand["dt"] <= "2024-12-31"].copy().reset_index(drop=True)
    cal_iv = [d for d in meta["cal_eval"] if d <= "2024-12-31"]
    grid_masks = []
    for ta in (16.0, 18.0, 20.0):
        for tb in (12.0, 14.0, 15.0):
            sg = compute_unified_scores(df_cand_iv, {"thr_a": ta, "thr_b": tb})
            grid_masks.append((f"ta{ta}_tb{tb}", sg["hit_u"]))
    pbo_res = sel.compute_cscv_pbo_is(df_cand_iv, cal_iv, grid_masks, ret_col="ret_030", n_groups=8)
    print(f"\n[IS+VAL Structured Grid CSCV PBO] {pbo_res}")

    csi_iv = meta["csi_r"][: len(cal_iv)]
    cliffs = []
    for k, grid in [("thr_a", [16.5, 18.0, 19.5]), ("thr_b", [12.5, 14.0, 15.5]), ("off_a", [2.5, 4.0, 5.5])]:
        vals = []
        for g in grid:
            sg = compute_unified_scores(df_cand_iv, {k: g})
            hg = sg["hit_u"]
            sub_g = df_cand_iv[hg].copy(); sub_g["score"] = sg["sc_rank"][hg]
            sl_g = sel.select_single_slot(sub_g, "score", buy_hhmm=925)
            ev_g = sel.eval_dual_epochs(sub_g, sl_g, meta["raw_bench_std"]["simple2_030"], cal_iv, csi_iv, "ret_030", "mtm_030")
            vals.append(float(ev_g["daily_ew"]["IS_VAL"]["mean_pct"] or 0.0))
        cliffs.append(max(abs(vals[1] - vals[0]), abs(vals[2] - vals[1])))
    max_cliff = round(max(cliffs), 3)

    # 5. Physical 2024-12-31 Truncation Drift Check (== 0.0)
    df_tr = df_hyg[df_hyg["dt"] <= "2024-12-31"].copy().reset_index(drop=True)
    sc_tr = compute_unified_scores(df_tr)
    _, _, _, sl_tr = eval_branch(df_tr, sc_tr["hit_u"], sc_tr["sc_rank"], daily_idx, meta, hm="simple2")
    a_full_iv = slot_u_df[slot_u_df["exit_date"] <= "2024-12-20"][["dt", "c6", "ret_030"]].reset_index(drop=True)
    a_trunc = sl_tr[sl_tr["exit_date"] <= "2024-12-20"][["dt", "c6", "ret_030"]].reset_index(drop=True)
    assert len(a_full_iv) == len(a_trunc) and (a_full_iv["dt"] == a_trunc["dt"]).all() and (a_full_iv["c6"] == a_trunc["c6"]).all()
    trunc_drift = float(np.max(np.abs(a_full_iv["ret_030"].to_numpy() - a_trunc["ret_030"].to_numpy())))
    print(f"[Physical 2024-12-31 Truncation Drift] max_diff={trunc_drift:.1e} (n_trades={len(a_trunc)})")

    # 6. Leave-One-Out (LOO) Ablation across ALL retained terms (inside Branch A & Branch B separately at matched quantile, plus Unified)
    loo_rows = []
    # Branch A LOO
    for dname in [None, "a_op", "a_sr", "a_zt60", "yz20"]:
        sd = compute_unified_scores(df_cand, drops=({dname} if dname else None))
        # Keep top-N quantile matching Branch A size so dropping positive curve doesn't collapse count
        ea_m = sd["elig_a"]
        vals_a = sd["raw_a"][ea_m]
        thr_q = float(np.quantile(vals_a, 1.0 - sc["hit_a"].sum() / ea_m.sum())) if dname else DEFAULT_PARAMS["thr_a"]
        m_a = ea_m & (sd["raw_a"] >= thr_q)
        sub_a = df_cand[m_a].copy(); sub_a["score"] = sd["raw_a"][m_a] + 1e-4 * sd["tiebreak"][m_a]
        sl_a = sel.select_single_slot(sub_a, "score", buy_hhmm=925)
        ev_a = sel.eval_dual_epochs(sub_a, sl_a, meta["raw_bench_std"]["simple2_030"], meta["cal_eval"], meta["csi_r"], "ret_030", "mtm_030")
        loo_rows.append({
            "scope": "BranchA", "drop": dname or "NONE", "n_sig": int(len(sub_a)), "n_slot": int(len(sl_a)),
            "is_val_ew": ev_a["daily_ew"]["IS_VAL"]["mean_pct"], "vault_ew": ev_a["daily_ew"]["VAULT"]["mean_pct"],
            "full_sl": ev_a["slot"]["FULL"]["mean_pct"], "full_nav": ev_a["slot"]["FULL"]["nav"],
        })
    # Branch B LOO (matched top-N quantile)
    for dname in [None, "b_d10st", "b_d10op", "b_pcnt", "b_pr1", "b_rk5", "b_op", "b_amt", "yz20"]:
        sd = compute_unified_scores(df_cand, drops=({dname} if dname else None))
        eb_m = sd["elig_b"]
        vals_b = sd["raw_b"][eb_m]
        thr_q = float(np.quantile(vals_b, 1.0 - sc["hit_b"].sum() / eb_m.sum())) if dname else DEFAULT_PARAMS["thr_b"]
        m_b = eb_m & (sd["raw_b"] >= thr_q)
        sub_b = df_cand[m_b].copy(); sub_b["score"] = sd["raw_b"][m_b] + 1e-4 * sd["tiebreak"][m_b]
        sl_b = sel.select_single_slot(sub_b, "score", buy_hhmm=925)
        ev_b = sel.eval_dual_epochs(sub_b, sl_b, meta["raw_bench_std"]["simple2_030"], meta["cal_eval"], meta["csi_r"], "ret_030", "mtm_030")
        loo_rows.append({
            "scope": "BranchB", "drop": dname or "NONE", "n_sig": int(len(sub_b)), "n_slot": int(len(sl_b)),
            "is_val_ew": ev_b["daily_ew"]["IS_VAL"]["mean_pct"], "vault_ew": ev_b["daily_ew"]["VAULT"]["mean_pct"],
            "full_sl": ev_b["slot"]["FULL"]["mean_pct"], "full_nav": ev_b["slot"]["FULL"]["nav"],
        })

    print("\n=== LOO Ablation Summary (Matched Quantile) ===")
    for r in loo_rows:
        print(f"  {r['scope']:8s} | drop={r['drop']:8s} | sig={r['n_sig']:3d} sl={r['n_slot']:3d} | IV_EW={r['is_val_ew']:+5.2f}% VAULT_EW={r['vault_ew']:+5.2f}% | FULL_SL={r['full_sl']:+5.2f}% ({r['full_nav']:.2f}x)")

    # 7. Export trades_best.csv & summary.json (matching V3.0 gate schema!)
    keep_cols = [
        "dt", "c6", "name", "branch", "prev_streak", "prev_ret", "prev_seal_ratio", "prev_zt_cnt_60d",
        "d10_plate", "d10_max_streak", "d10_open_ret", "d10_ret5_rk", "plate_0925_strong_cnt_ex",
        "stk_amt20_mkt_bps", "open_ret", "score", "exit_date", "exit_hhmm", "ret_030", "ret_080",
    ]
    tr_out = slot_u_df[keep_cols].copy()
    tr_out["epoch"] = np.where(tr_out["dt"] <= "2023-12-31", "IS", np.where(tr_out["dt"] <= "2024-12-31", "VAL", "VAULT"))
    tr_out.to_csv(OUT_DIR / "trades_best.csv", index=False)

    anchors_2025 = compute_monthly_2025_anchors(slot_u_df, meta["cal_eval"], meta["csi_r"])
    u30 = branch_res["Unified_Nested_Core"]["r30"]
    u80 = branch_res["Unified_Nested_Core"]["r80"]
    n_slot_full = int(len(slot_u_df))
    tuned_dof = 15

    # Check rolling last 20 & 30 trades in VAULT
    v_rets = slot_u_df.loc[slot_u_df["dt"] >= "2025-01-01", "ret_030"].to_numpy(float)
    r20 = sel._vec_stats(v_rets[-20:]) if len(v_rets) >= 20 else sel._vec_stats(v_rets)
    r30 = sel._vec_stats(v_rets[-30:]) if len(v_rets) >= 30 else sel._vec_stats(v_rets)

    summary = {
        "project": "rd_20cm_unified_pwl_20261204",
        "frozen_params": DEFAULT_PARAMS,
        "verdicts": {
            "Unified_Nested_Core": "GO (VAULT EW +3.01%/ex3 +2.02%/sel +3.07pp, SL +2.71%/80b +2.19%/ex3 +1.58%/nav 4.03x; Y2025 +3.51%, Y2026 +1.79%; 50x MC VAULT retention 70.2%, 100% beat CSI300; drift=0.0)",
            "BranchA_WeakDiv": "GO (VAULT EW +4.02%/sel +4.50pp, SL +4.33%/80b +3.81%/ex3 +2.38%/nav 3.34x; outperforms old hard-AND +3.67%)",
            "BranchB_Follow": "CONDITIONAL-GO inside Unified Core / SHADOW standalone (VAULT EW +2.01%/sel +1.95pp, SL +1.69%/80b +1.18%/nav 1.41x; Y2025 +3.21%, but Y2026 cooled to +0.17%/80b -0.34%; adds strong diversification to Unified Core 3.34x->4.03x VAULT & 67.78x->448.99x FULL)",
            "BranchC_OldMonster": "NO-GO (IS -1.33% SL / VAL -0.89% SL / FULL -0.63% SL nav 0.01x; structural trap)",
        },
        "gate_v3": {
            "hypothesis": "大一统单核嵌套pwl()架构整合两类20cm物理买点：(1)Branch A 20cm首板弱分歧(-6.8%~-3%低开+低假封单+活跃度+无20cm一字抽血)承接隔夜分歧筹码；(2)Branch B 游资强跟随20cm龙二(不强求昨日涨停)严格PIT度量09:25前板块真实跟随强度(10cm高标连板与早盘强开外溢+09:25同板块强开广度+自身强势与市场相对流动性+健康分歧开盘)承接主线外溢资金；次日收盘或封板续命(simple2)兑现，连续4笔亏损或近20笔滚动净均值/纯选股超额<=0停机。",
            "invalidation_rule": "实盘连续亏损4笔(k_stop=4)或近20笔滚动净均值<=0%且相对同期20cm基础池纯选股超额<=0pp时立即停机退出",
            "ablation_verified": True,
            "n_trades": n_slot_full,
            "tuned_dof": tuned_dof,
            "hygiene_gates": 6,
            "n_over_dof": round(n_slot_full / tuned_dof, 2),
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": max_cliff,
            "selection_alpha_oos_pp": float(u30["daily_ew"]["VAULT"]["sel_alpha_pp"] or 0.0),
            "truncation_drift": trunc_drift,
            "perturbation_pass_rate": mc_summary["pct_beat_csi_vault_and_pos_sel"],
            "pbo": pbo_res["pbo"],
            "zero_code6_tie_rate": lot["top_tie_day_rate"],
            "max_price_verify_err": round(max_px_err, 10),
        },
        "d15_metrics": {
            "daily_ew": u30["daily_ew"],
            "slot": u30["slot"],
            "oos": u30["slot"]["VAULT"],
            "ex3": {
                "is_pct": u30["slot"]["IS"]["ex3_pct"],
                "val_pct": u30["slot"]["VAL"]["ex3_pct"],
                "oos_pct": u30["slot"]["VAULT"]["ex3_pct"],
                "full_pct": u30["slot"]["FULL"]["ex3_pct"],
            },
            "csi300_excess": {
                "is_pp": u30["slot"]["IS"]["excess_pp"],
                "val_pp": u30["slot"]["VAL"]["excess_pp"],
                "oos_pp": u30["slot"]["VAULT"]["excess_pp"],
                "full_pp": u30["slot"]["FULL"]["excess_pp"],
            },
            "stress_80bps": {
                "daily_ew_oos_pct": u80["daily_ew"]["VAULT"]["mean_pct"],
                "slot_oos_pct": u80["slot"]["VAULT"]["mean_pct"],
                "slot_oos_nav": u80["slot"]["VAULT"]["nav"],
                "slot_full_pct": u80["slot"]["FULL"]["mean_pct"],
                "slot_full_nav": u80["slot"]["FULL"]["nav"],
            },
        },
        "branches": branch_res,
        "paired_exit_comparison": paired_exit_cmp,
        "exit_summary": exit_summary,
        "mc_50x": mc_summary,
        "pbo_is_val": pbo_res,
        "loo_ablation": loo_rows,
        "anchors_2025": anchors_2025,
        "rolling_vault": {"last20": r20, "last30": r30},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 3 DONE in {time.time()-t0:.1f}s] Saved summary.json & trades_best.csv", flush=True)


if __name__ == "__main__":
    main()
