#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_is_probe.py
Strictly IS (2016-01-04 .. 2023-12-31) zero-OOS-peeking empirical probe:
  1. Verifies S2FrontierEnv RSS (<1.8 GB).
  2. Evaluates all 60 W2A steel factors inside each W1B regime slice (STATE_1, STATE_2_BULL,
     STATE_2_CHOP, STATE_3_PHARMA, TMT_OVERSOLD_REV) strictly on IS (2016-2023).
  3. Tests W1A SW2 vs SW3 sector filters, PM new-face signals, and anti-chasing micro-gates on IS.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_frontier_env import FRONTIER_DIR, S2FrontierEnv, cost_pair, rss_mb


def _fwd_ret_30(env: S2FrontierEnv, t_cur: int, j_arr: np.ndarray, H: int, bc: float, sc: float) -> np.ndarray:
    out = np.full(len(j_arr), np.nan, dtype=np.float64)
    tx_base = t_cur + H
    if tx_base >= env.T:
        return out
    for idx, j in enumerate(j_arr):
        ao_e = float(env.ao[t_cur, j])
        if not np.isfinite(ao_e) or ao_e <= 0:
            continue
        tx = tx_base
        li = int(env.last_idx[j])
        while tx < env.T - 1 and tx < li and not env.sell_ok[tx, j]:
            tx += 1
        if tx >= li and li >= t_cur:
            ax = float(env.ac_ff[li, j])
        else:
            ax = float(env.ao[tx, j])
        if np.isfinite(ax) and ax > 0:
            out[idx] = (ax * (1.0 - sc)) / (ao_e * (1.0 + bc)) - 1.0
    return out


def main() -> None:
    t0 = time.time()
    # Strictly truncate env to 2023-12-31 for IS probe so zero 2024+ data is even in memory!
    env = S2FrontierEnv(cutoff_date="2023-12-31", load_w1a=True, load_pm=True)
    bc, sc = cost_pair(30)
    T = env.T
    print(f"[IS Probe] Loaded IS-only env T={T} ({env.dates[0]}..{env.dates[-1]}) RSS={rss_mb()} MB", flush=True)

    # Identify regime slices in IS (step=5 trading days to avoid overlapping bias)
    slices = {
        "STATE_1": (env.states == "STATE_1_UNIPOLAR_MAINLINE"),
        "STATE_2_ALL": (env.states == "STATE_2_FAST_ROTATION"),
        "STATE_2_BULL": (env.states == "STATE_2_FAST_ROTATION") & (env.csi300_ab60_t1 == 1),
        "STATE_2_CHOP": (env.states == "STATE_2_FAST_ROTATION") & (env.csi300_ab60_t1 == 0),
        "STATE_3": (env.states == "STATE_3_TECH_EARLY_BREAK_DEFENSE"),
        "TMT_OVERSOLD": (env.tmt_ov_gate == 1),
    }
    for k, m in slices.items():
        print(f"  Slice {k:14s}: {int(m.sum()):4d} days in IS", flush=True)

    tmt_ids = np.array([env.m1[x] for x in ("电子", "通信", "计算机", "传媒")], dtype=np.int16)
    ph_id = env.m1["医药生物"]

    # Precompute forward returns for all eligible stocks every 5 days across IS
    eval_ts = list(range(2, T - 35, 5))
    # Also collect every day for STATE_3 & TMT_OVERSOLD since they are rare
    rare_ts = sorted(set(np.flatnonzero(slices["STATE_3"] | slices["TMT_OVERSOLD"]).tolist()))
    rare_ts = [t for t in rare_ts if 2 <= t < T - 35]

    horizons = (5, 10, 20, 30)
    pre_pool: dict[int, tuple[np.ndarray, dict[int, np.ndarray]]] = {}
    all_ts = sorted(set(eval_ts) | set(rare_ts))
    for t_cur in all_ts:
        t_sig = t_cur - 1
        cands = np.flatnonzero(env.sig_liq[t_sig] & env.buy_ok[t_cur])
        if len(cands) < 10:
            continue
        fmap = {H: _fwd_ret_30(env, t_cur, cands, H, bc, sc) for H in horizons}
        pre_pool[t_cur] = (cands, fmap)

    # 1. Rank all 60 W2A factors per regime slice strictly in IS
    probe_out: dict[str, list[dict]] = {}
    configs = [
        ("STATE_1", eval_ts, None, 20, "All"),
        ("STATE_1", eval_ts, None, 30, "All"),
        ("STATE_2_BULL", eval_ts, None, 20, "All"),
        ("STATE_2_CHOP", eval_ts, None, 10, "All"),
        ("STATE_2_CHOP", eval_ts, None, 20, "All"),
        ("STATE_3", rare_ts, "PHARMA", 5, "Pharma"),
        ("TMT_OVERSOLD", rare_ts, "TMT", 10, "TMT"),
        ("TMT_OVERSOLD", rare_ts, "TMT", 20, "TMT"),
    ]

    for sl_nm, t_list, sec_flt, H, lbl in configs:
        msk = slices[sl_nm]
        used_ts = [t for t in t_list if msk[t] and t in pre_pool]
        # thin rare_ts to >= 5d apart so trades are independent
        if t_list is rare_ts:
            thinned = []
            last_t = -99
            for t in used_ts:
                if t - last_t >= 5:
                    thinned.append(t)
                    last_t = t
            used_ts = thinned

        rows = []
        for fn in env.w2a_names:
            t3_r, t5_r, t10_r, ics = [], [], [], []
            for t_cur in used_ts:
                t_sig = t_cur - 1
                cands, fmap = pre_pool[t_cur]
                sub_m = np.ones(len(cands), dtype=bool)
                if sec_flt == "PHARMA":
                    sub_m = (env.sw1[t_sig, cands] == ph_id)
                elif sec_flt == "TMT":
                    sub_m = np.isin(env.sw1[t_sig, cands], tmt_ids)
                c_sub = cands[sub_m]
                y_sub = fmap[H][sub_m]
                if len(c_sub) < 8:
                    continue
                x_raw = env.w2a_row(t_sig, fn, default=np.nan)[c_sub]
                ok = np.isfinite(x_raw) & np.isfinite(y_sub)
                if ok.sum() < 8:
                    continue
                xv = x_raw[ok].astype(np.float64)
                yv = y_sub[ok].astype(np.float64)
                if xv.std() <= 1e-9:
                    continue
                ord_i = np.argsort(-xv, kind="mergesort")
                sy = yv[ord_i]
                t3_r.append(float(np.mean(sy[:3])))
                t5_r.append(float(np.mean(sy[:min(5, len(sy))])))
                t10_r.append(float(np.mean(sy[:min(10, len(sy))])))
                rx = rankdata(xv); ry = rankdata(yv)
                rx -= rx.mean(); ry -= ry.mean()
                dn = np.linalg.norm(rx) * np.linalg.norm(ry)
                if dn > 1e-9:
                    ics.append(float(np.dot(rx, ry) / dn))
            if len(t5_r) < 5:
                continue
            a3 = np.array(t3_r); a5 = np.array(t5_r); a10 = np.array(t10_r)
            rows.append({
                "factor": fn,
                "n_periods": len(a5),
                "ic": round(float(np.mean(ics)), 4) if ics else 0.0,
                "t3_mean": round(float(a3.mean() * 100), 2),
                "t3_wr": round(float((a3 > 0).mean() * 100), 1),
                "t5_mean": round(float(a5.mean() * 100), 2),
                "t5_wr": round(float((a5 > 0).mean() * 100), 1),
                "t10_mean": round(float(a10.mean() * 100), 2),
                "t10_wr": round(float((a10 > 0).mean() * 100), 1),
            })
        df_r = pd.DataFrame(rows)
        key = f"{sl_nm}_{lbl}_H{H}"
        if not df_r.empty:
            df_r["combo_sc"] = df_r["t5_mean"] + 0.15 * (df_r["t5_wr"] - 50.0) + 30.0 * df_r["ic"]
            df_r = df_r.sort_values("combo_sc", ascending=False).drop(columns=["combo_sc"])
            print(f"\n=== TOP 12 IS Factors: {key} (periods={used_ts[0] if used_ts else 0}.. n={len(used_ts)}) ===", flush=True)
            print(df_r.head(12).to_string(index=False), flush=True)
            probe_out[key] = df_r.head(20).to_dict(orient="records")

    # 2. Test W1A SW2/SW3 + PM + Anti-Chase combinations strictly on IS (2016-2023)
    print("\n=== IS Sector x Stock Regime Combination Probe ===", flush=True)
    sw2_desoe = env.w1a_sw2["desoe_strength_20d"]
    sw2_ret20 = env.w1a_sw2["ex_top3_ew_ret_20d"]
    sw2_ret5 = env.w1a_sw2["ex_top3_ew_ret_5d"]
    sw2_pma20 = env.w1a_sw2["pct_above_ma20"]
    sw2_pma20_chg5 = env.w1a_sw2["pct_above_ma20_chg5d"]
    sw2_fl120 = env.w1a_sw2["flash_share_120d"]
    sw2_ov = env.w1a_sw2["overnight_share"]
    sw2_brfc = env.w1a_sw2["broker_first_cov_share"]
    sw2_l3 = env.w1a_sw2["inst_lead_minus_retail_lag_3layer"]
    sw2_gold = env.w1a_sw2["early_inst_golden_flag"]
    sw2_retlag = env.w1a_sw2["retail_lag_pct_rank"]
    sw2_p95 = env.w1a_sw2["ind_rep_crowding_p95_flag"]
    sw2_n2y = env.w1a_sw2["n_stocks_amt20_ge2y"]

    sw3_desoe = env.w1a_sw3["desoe_strength_20d"]
    sw3_ret20 = env.w1a_sw3["ex_top3_ew_ret_20d"]
    sw3_pma20 = env.w1a_sw3["pct_above_ma20"]
    sw3_n2y = env.w1a_sw3["n_stocks_amt20_ge2y"]

    def _test_rule(name: str, sl_nm: str, H: int, scorer_fn, top_k: int = 3, max_per_sw2: int = 1):
        msk = slices[sl_nm]
        used_ts = [t for t in eval_ts if msk[t] and t in pre_pool]
        all_tr = []
        p_means = []
        for t_cur in used_ts:
            t_sig = t_cur - 1
            cands, fmap = pre_pool[t_cur]
            picks, scores = scorer_fn(t_sig, cands)
            if len(picks) == 0:
                continue
            ord_i = np.argsort(-scores)
            chosen, seen_s = [], set()
            for idx_k in ord_i:
                j = int(picks[idx_k])
                s2 = int(env.sw2[t_sig, j])
                if max_per_sw2 > 0 and s2 in seen_s:
                    continue
                chosen.append(j)
                seen_s.add(s2)
                if len(chosen) >= top_k:
                    break
            # map chosen back to pre_pool fmap
            c_map = {int(c): i for i, c in enumerate(cands)}
            rs = [float(fmap[H][c_map[j]]) for j in chosen if j in c_map and np.isfinite(fmap[H][c_map[j]])]
            if rs:
                all_tr.extend(rs)
                p_means.append(float(np.mean(rs)))
        arr = np.array(all_tr, dtype=np.float64)
        pm = np.array(p_means, dtype=np.float64)
        if len(arr) == 0:
            print(f"  {name:42s} | n_p=0", flush=True)
            return
        print(
            f"  {name:42s} | n_p={len(pm):3d}/{len(used_ts):3d} n_tr={len(arr):3d} | "
            f"tr_mean={arr.mean()*100:+6.2f}% tr_WR={(arr>0).mean()*100:5.1f}% | "
            f"per_mean={pm.mean()*100:+6.2f}% per_WR={(pm>0).mean()*100:5.1f}%",
            flush=True,
        )

    def _sc_w1b_unip(t_sig, cands):
        # Replicate W1B UNIP_EMERG_MID for baseline comparison
        r20s = sw2_ret20[t_sig]
        n2s = sw2_n2y[t_sig]
        elig = np.isfinite(r20s) & (n2s >= 3) & (r20s >= 0.0) & (r20s <= 0.15)
        s2_ids = env.sw2[t_sig, cands]
        ok = elig[np.clip(s2_ids, 0, len(r20s) - 1)] & (env.fmv[t_sig, cands] <= 1500.0) & env.ab20[t_sig, cands] & (env.pe[t_sig, cands] > 0) & (env.pe[t_sig, cands] < 60) & (env.r20[t_sig, cands] <= 0.12) & (env.r5[t_sig, cands] <= 0.03)
        sel = cands[ok]
        return sel, env.fmv[t_sig, sel]

    def _sc_unip_steel(t_sig, cands):
        s2 = env.sw2[t_sig, cands]
        s3 = env.sw3[t_sig, cands]
        des2 = np.nan_to_num(sw2_desoe[t_sig, np.clip(s2, 0, sw2_desoe.shape[1]-1)], nan=0.0)
        des3 = np.nan_to_num(sw3_desoe[t_sig, np.clip(s3, 0, sw3_desoe.shape[1]-1)], nan=0.0)
        sr20 = np.nan_to_num(sw2_ret20[t_sig, np.clip(s2, 0, sw2_ret20.shape[1]-1)], nan=0.0)
        pma = np.nan_to_num(sw2_pma20[t_sig, np.clip(s2, 0, sw2_pma20.shape[1]-1)], nan=0.0)
        p95 = np.nan_to_num(sw2_p95[t_sig, np.clip(s2, 0, sw2_p95.shape[1]-1)], nan=0.0)
        l3 = np.nan_to_num(sw2_l3[t_sig, np.clip(s2, 0, sw2_l3.shape[1]-1)], nan=0.0)
        rlag = np.nan_to_num(sw2_retlag[t_sig, np.clip(s2, 0, sw2_retlag.shape[1]-1)], nan=0.5)
        brfc = np.nan_to_num(sw2_brfc[t_sig, np.clip(s2, 0, sw2_brfc.shape[1]-1)], nan=0.0)
        fl120 = np.nan_to_num(sw2_fl120[t_sig, np.clip(s2, 0, sw2_fl120.shape[1]-1)], nan=0.0)

        # Avoid overheat sector & anti-old-king weak desoe
        sec_ok = (p95 < 1.0) & (rlag < 0.85) & (sr20 >= -0.05) & (sr20 <= 0.22) & (pma >= 0.45)
        stk_ok = (env.pe[t_sig, cands] > 0) & (env.pe[t_sig, cands] < 90) & env.ab20[t_sig, cands] & (env.r5[t_sig, cands] <= 0.05) & (env.r20[t_sig, cands] <= 0.18)
        m = sec_ok & stk_ok
        sel = cands[m]
        if len(sel) == 0:
            return sel, np.array([])
        # W2A steel composite on sel
        w_pm = np.nan_to_num(env.w2a_row(t_sig, "d4_pm_w_chg_1q")[sel], nan=0.0)
        w_ep = np.nan_to_num(env.w2a_row(t_sig, "d5_pre_implied_ep")[sel], nan=0.0)
        w_pe = np.nan_to_num(env.w2a_row(t_sig, "d4_sa_bell_x_pe35")[sel], nan=0.0)
        w_dbl = np.nan_to_num(env.w2a_row(t_sig, "d5_dbl_inflect_score")[sel], nan=0.0)
        w_ord = np.nan_to_num(env.w2a_row(t_sig, "d5_fwd_order_x_margin_inf")[sel], nan=0.0)
        w_cap = np.nan_to_num(env.w2a_row(t_sig, "d2_cap_log_fmv")[sel], nan=5.0)
        w_ir = np.nan_to_num(env.w2a_row(t_sig, "d7_ir_qa_cnt_30d")[sel], nan=0.0)
        pm_new = (env.pm_new_entry[t_sig, sel] > 0).astype(np.float64)
        sc_arr = (
            0.35 * np.clip(w_pm / 5.0, -1.0, 2.0)
            + 0.35 * np.clip(w_ep * 10.0, -1.0, 2.0)
            + 0.30 * w_pe
            + 0.25 * (w_dbl / 3.0)
            + 0.30 * w_ord
            + 0.25 * pm_new
            + 0.20 * np.clip((w_cap - 4.5) / 2.0, 0.0, 1.5)
            + 0.20 * np.clip(w_ir / 5.0, 0.0, 1.0)
            + 0.35 * np.clip(des2[m] * 3.0, -1.0, 2.0)
            + 0.20 * np.clip(des3[m] * 3.0, -1.0, 2.0)
            + 0.25 * np.clip(l3[m], -1.0, 2.0)
            + 0.15 * np.clip(brfc[m] * 5.0, 0.0, 1.0)
            + 0.15 * np.clip(fl120[m] * 50.0, 0.0, 1.0)
        )
        return sel, sc_arr

    def _sc_s2_bull_steel(t_sig, cands):
        return _sc_unip_steel(t_sig, cands)

    def _sc_s2_chop_sniper(t_sig, cands):
        # FastRot Chop: high-WR pullback + W2A D8/D7/D4/D3 + low retail lag
        s2 = env.sw2[t_sig, cands]
        p95 = np.nan_to_num(sw2_p95[t_sig, np.clip(s2, 0, sw2_p95.shape[1]-1)], nan=0.0)
        rlag = np.nan_to_num(sw2_retlag[t_sig, np.clip(s2, 0, sw2_retlag.shape[1]-1)], nan=0.5)
        l3 = np.nan_to_num(sw2_l3[t_sig, np.clip(s2, 0, sw2_l3.shape[1]-1)], nan=0.0)
        sr20 = np.nan_to_num(sw2_ret20[t_sig, np.clip(s2, 0, sw2_ret20.shape[1]-1)], nan=0.0)
        m = (p95 < 1.0) & (rlag < 0.80) & (sr20 < 0.08) & (env.pe[t_sig, cands] > 0) & (env.pe[t_sig, cands] < 65) & (env.r5[t_sig, cands] <= 0.04) & (env.r20[t_sig, cands] <= 0.08)
        sel = cands[m]
        if len(sel) == 0:
            return sel, np.array([])
        w_pm = np.nan_to_num(env.w2a_row(t_sig, "d4_pm_w_chg_1q")[sel], nan=0.0)
        w_rot = np.nan_to_num(env.w2a_row(t_sig, "d8_def_rotate_back_tech_core")[sel], nan=0.0)
        w_tmtov = np.nan_to_num(env.w2a_row(t_sig, "d8_def_tmt_oversold_rebound_x_tmt")[sel], nan=0.0)
        w_ir = np.nan_to_num(env.w2a_row(t_sig, "d7_ir_qa_cnt_30d")[sel], nan=0.0)
        w_nf = np.nan_to_num(env.w2a_row(t_sig, "d3_nf_non_crowd_x_dbl_inflect")[sel], nan=0.0)
        w_rev = np.nan_to_num(env.w2a_row(t_sig, "d4_sa_add_x_rev_acc")[sel], nan=0.0)
        w_ep = np.nan_to_num(env.w2a_row(t_sig, "d5_pre_implied_ep")[sel], nan=0.0)
        sc_arr = (
            0.35 * np.clip(w_pm / 5.0, -1.0, 2.0)
            + 0.45 * np.clip(w_rot, 0.0, 1.5)
            + 0.45 * np.clip(w_tmtov, 0.0, 1.5)
            + 0.30 * np.clip(w_ir / 5.0, 0.0, 1.5)
            + 0.30 * np.clip(w_nf, 0.0, 1.5)
            + 0.30 * np.clip(w_rev, 0.0, 1.5)
            + 0.30 * np.clip(w_ep * 10.0, -1.0, 2.0)
            + 0.25 * np.clip(l3[m], -1.0, 2.0)
        )
        return sel, sc_arr

    _test_rule("W1B_UNIP_BASE (H30, top3)", "STATE_1", 30, _sc_w1b_unip, top_k=3)
    _test_rule("W2_UNIP_STEEL (H20, top3)", "STATE_1", 20, _sc_unip_steel, top_k=3)
    _test_rule("W2_UNIP_STEEL (H30, top3)", "STATE_1", 30, _sc_unip_steel, top_k=3)
    _test_rule("W2_UNIP_STEEL (H30, top1)", "STATE_1", 30, _sc_unip_steel, top_k=1)
    _test_rule("W2_S2_BULL_STEEL (H20, top3)", "STATE_2_BULL", 20, _sc_s2_bull_steel, top_k=3)
    _test_rule("W2_S2_BULL_STEEL (H30, top3)", "STATE_2_BULL", 30, _sc_s2_bull_steel, top_k=3)
    _test_rule("W2_S2_CHOP_SNIPER (H10, top2)", "STATE_2_CHOP", 10, _sc_s2_chop_sniper, top_k=2)
    _test_rule("W2_S2_CHOP_SNIPER (H20, top2)", "STATE_2_CHOP", 20, _sc_s2_chop_sniper, top_k=2)

    FRONTIER_DIR.mkdir(parents=True, exist_ok=True)
    (FRONTIER_DIR / "_is_probe_summary.json").write_text(json.dumps(probe_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[IS Probe DONE] elapsed={time.time()-t0:.1f}s | peak_RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
