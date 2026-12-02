#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Phase 1-3 diagnostics, 7-fold small-sample anti-overfitting checks, K-line & truncation audits."""
from __future__ import annotations

import itertools, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

import _core_sim as cs
import _p6_common as p6


def _sdict_from_e4(ctx: dict, sub: pd.DataFrame, score_arr: np.ndarray, thr: int) -> dict[int, list[dict]]:
    env = ctx["env"]
    dates, T, tk2m = env.dates, env.T, ctx["tk2m"]
    m = score_arr >= thr
    if not m.any():
        return {}
    ta = sub["ts"].to_numpy(int)[m]
    tka = sub["ticker"].to_numpy(str)[m]
    sca = score_arr[m]
    r20a = sub["r20v"].to_numpy(float)[m]
    d_map: dict[int, list[dict]] = {}
    for k in range(len(ta)):
        ts, tk = int(ta[k]), str(tka[k])
        if tk not in tk2m:
            continue
        m_idx = tk2m[tk]
        ent_t = ts + 1
        ok_b, gap_pct = False, 0.0
        if ent_t < T:
            ok_px = bool(env.ht[ent_t, m_idx] and env.buy_d[ent_t, m_idx] and np.isfinite(env.ao[ent_t, m_idx]) and env.ao[ent_t, m_idx] > 0)
            px_e = float(env.ao[ent_t, m_idx]) if ok_px else np.nan
            pac_v = float(env.pac[ent_t, m_idx])
            ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(env.ac_ff[ts, m_idx])
            if ok_px and np.isfinite(ref_px) and ref_px > 0:
                gap = px_e / ref_px - 1.0
                ok_b = not (gap > 0.08 or (r20a[k] > 0.0 and gap > 0.05))
                gap_pct = round(gap * 100.0, 2)
        d_map.setdefault(ts, []).append({
            "m": m_idx, "score": int(sca[k]), "rank": 1, "buyable_next": ok_b,
            "gap_pct": gap_pct, "name": tk, "sw2": "NA",
        })
    for ts, lst in d_map.items():
        lst.sort(key=lambda x: (x["score"], -x["m"]), reverse=True)
        for rk, it in enumerate(lst, 1):
            it["rank"] = rk
    return d_map


def run_timing_horizon_and_path(ctx: dict) -> dict:
    grid_rows = []
    for dly in (0, 1, 2, 3):
        for H in (10, 15, 20, 25, 30, 40):
            if dly > 0 and H != 20:
                continue
            sp = {"S4": ("S4_BEAR_V2", 118, H)}
            rb, eb = cs.sim_portfolio(ctx, sp, "PURE_TIME_NO_SL", "A3b", delay=dly)
            ra, ea = cs.sim_portfolio(ctx, sp, "PEAK_IN_WINDOW", "A3b", delay=dly)
            grid_rows.append({
                "delay": dly, "H": H,
                "IS_B_n": eb["IS"]["n_trades"], "IS_B_wr": eb["IS"]["win_rate_pct"], "IS_B_mult": eb["IS"]["mult"], "IS_B_ex3": eb["IS"]["ex_top3_mult"], "IS_B_mdd": eb["IS"]["mdd_pct"],
                "OOS_B_n": eb["OOS"]["n_trades"], "OOS_B_wr": eb["OOS"]["win_rate_pct"], "OOS_B_mult": eb["OOS"]["mult"],
                "5Y_B_n": eb["5Y"]["n_trades"], "5Y_B_mult": eb["5Y"]["mult"], "5Y_B_ex3": eb["5Y"]["ex_top3_mult"],
                "IS_A_mult": ea["IS"]["mult"], "OOS_A_mult": ea["OOS"]["mult"], "5Y_A_mult": ea["5Y"]["mult"],
            })

    # Segmented day-slice path on S4_BEAR_V2 (thr=118, H=20)
    env = ctx["env"]
    rb20, _ = cs.sim_portfolio(ctx, {"S4": ("S4_BEAR_V2", 118, 20)}, "PURE_TIME_NO_SL", "A3b")
    tr = rb20["trades"]
    segs = [(0, 5, "D1_5"), (5, 10, "D6_10"), (10, 20, "D11_20"), (20, 30, "D21_30"), (30, 40, "D31_40")]
    path_stats = {}
    for scope_nm, sub in [("IS", tr[tr["signal_date"] <= "2024-12-31"]), ("ALL", tr)]:
        out_s = {}
        for s0, s1, nm in segs:
            vals = []
            for row in sub.itertuples(index=False):
                et = int(row.ent_t); m = ctx["tk2m"][str(row.ticker)]
                t_a = et if s0 == 0 else min(env.T - 1, et + s0 - 1)
                t_b = min(env.T - 1, et + s1 - 1)
                if t_b <= t_a:
                    continue
                px_a = float(env.ao[et, m]) if s0 == 0 else float(env.ac_ff[t_a, m])
                px_b = float(env.ac_ff[t_b, m])
                if np.isfinite(px_a) and px_a > 0 and np.isfinite(px_b) and px_b > 0:
                    vals.append((px_b / px_a - 1.0) * 100.0)
            arr = np.array(vals, dtype=float)
            out_s[nm] = {"n": len(arr), "mean_pct": round(float(arr.mean()), 2) if len(arr) else None,
                         "med_pct": round(float(np.median(arr)), 2) if len(arr) else None,
                         "wr_pct": round(float((arr > 0).mean() * 100.0), 1) if len(arr) else None}
        path_stats[scope_nm] = out_s
    return {"timing_horizon_grid": grid_rows, "segmented_path": path_stats}


def run_7fold_small_sample_audit(ctx: dict) -> dict:
    e4 = ctx["e4_df"].copy()
    is_e4 = e4[e4["date"] <= "2024-12-31"].copy()
    v2_cols = ["b_sc20", "b_ux20", "b_us60", "b_i3", "b_s2d", "b_crw", "b_ign", "b_trpos", "b_clm", "b_br"]

    # Fold 1: Threshold plateau sweep (IS & OOS & 5Y) for V2 vs V0
    plateau_rows = []
    for var_nm, sc_col, thrs in [("S4_V0", "sc_v0", (114, 116, 118, 120, 122, 124)),
                                 ("S4_BEAR_V2", "sc_v2", (114, 116, 117, 118, 119, 120, 122))]:
        for th in thrs:
            sd = _sdict_from_e4(ctx, e4, e4[sc_col].to_numpy(np.int32), th)
            _, eb = cs.sim_portfolio(ctx, {"S4": ("CUSTOM", th, 20)}, "PURE_TIME_NO_SL", "A3b", sigs_override={"CUSTOM": sd})
            _, ea = cs.sim_portfolio(ctx, {"S4": ("CUSTOM", th, 20)}, "PEAK_IN_WINDOW", "A3b", sigs_override={"CUSTOM": sd})
            plateau_rows.append({
                "variant": var_nm, "thr": th,
                "IS_n": eb["IS"]["n_trades"], "IS_wr": eb["IS"]["win_rate_pct"], "IS_mult": eb["IS"]["mult"], "IS_ex3": eb["IS"]["ex_top3_mult"], "IS_mdd": eb["IS"]["mdd_pct"],
                "OOS_n": eb["OOS"]["n_trades"], "OOS_wr": eb["OOS"]["win_rate_pct"], "OOS_mult": eb["OOS"]["mult"],
                "5Y_n": eb["5Y"]["n_trades"], "5Y_mult": eb["5Y"]["mult"], "5Y_ex3": eb["5Y"]["ex_top3_mult"],
                "IS_A": ea["IS"]["mult"], "OOS_A": ea["OOS"]["mult"], "5Y_A": ea["5Y"]["mult"],
            })

    # Fold 2: Leave-One-Factor-Out (LOFO) ablation on S4_BEAR_V2 (thr=118 + adjusted thr)
    lofo_rows = []
    for col in v2_cols:
        sub_sc = e4["sc_v2"].to_numpy(np.int32) - e4[col].to_numpy(np.int32)
        mw = int(round(e4[e4["sc_v2"] >= 118][col].mean()))
        for lbl, t_adj in [(f"drop_{col}_at118", 118), (f"drop_{col}_adj", 118 - mw)]:
            sd = _sdict_from_e4(ctx, e4, sub_sc, t_adj)
            _, eb = cs.sim_portfolio(ctx, {"S4": ("CUSTOM", t_adj, 20)}, "PURE_TIME_NO_SL", "A3b", sigs_override={"CUSTOM": sd})
            _, ea = cs.sim_portfolio(ctx, {"S4": ("CUSTOM", t_adj, 20)}, "PEAK_IN_WINDOW", "A3b", sigs_override={"CUSTOM": sd})
            lofo_rows.append({
                "ablation": lbl, "mean_w": mw, "thr": t_adj,
                "IS_mult": eb["IS"]["mult"], "IS_ex3": eb["IS"]["ex_top3_mult"],
                "OOS_mult": eb["OOS"]["mult"], "5Y_mult": eb["5Y"]["mult"], "5Y_A": ea["5Y"]["mult"],
            })

    # Fold 3: Weight +-20%/+-30% & joint threshold perturbation (IS & Full 6Y, 200 MC runs)
    rng = np.random.default_rng(2026)
    pert_res = {}
    for scope_nm, sub_df in [("IS_2021_2024", is_e4), ("ALL_2021_2026", e4)]:
        mat = sub_df[v2_cols].to_numpy(np.float64)
        base_v2 = {}
        for pct, tjit in [(0.20, 0), (0.30, 0), (0.20, 2), (0.30, 3)]:
            m_b, ex_b, m_a = [], [], []
            for _ in range(200):
                w = 1.0 + rng.uniform(-pct, pct, size=(1, len(v2_cols)))
                sc_p = 50 + np.round((mat * w).sum(axis=1)).astype(np.int32)
                tp = 118 + (int(rng.integers(-tjit, tjit + 1)) if tjit > 0 else 0)
                sd = _sdict_from_e4(ctx, sub_df, sc_p, tp)
                _, eb = cs.sim_portfolio(ctx, {"S4": ("CUSTOM", tp, 20)}, "PURE_TIME_NO_SL", "A3b", sigs_override={"CUSTOM": sd})
                _, ea = cs.sim_portfolio(ctx, {"S4": ("CUSTOM", tp, 20)}, "PEAK_IN_WINDOW", "A3b", sigs_override={"CUSTOM": sd})
                wk = "IS" if scope_nm.startswith("IS") else "5Y"
                m_b.append(eb[wk]["mult"]); ex_b.append(eb[wk]["ex_top3_mult"]); m_a.append(ea[wk]["mult"])
            mb, eb_a, ma = np.array(m_b), np.array(ex_b), np.array(m_a)
            base_v2[f"w{int(pct*100)}_t{tjit}"] = {
                "B_med": round(float(np.median(mb)), 3), "B_p10": round(float(np.percentile(mb, 10)), 3), "B_p90": round(float(np.percentile(mb, 90)), 3),
                "pass_ge2x_pct": round(float((mb >= 2.0).mean() * 100.0), 1),
                "pass_ge3x_pct": round(float((mb >= 3.0).mean() * 100.0), 1),
                "ex3_med": round(float(np.median(eb_a)), 3), "pass_ex3_ge1_pct": round(float((eb_a >= 1.0).mean() * 100.0), 1),
                "A_med": round(float(np.median(ma)), 2),
            }
        pert_res[scope_nm] = base_v2
    # Fold 4: Leave-One-Year-Out (LOYO) & Per-Year Breakdown on locked S4_BEAR_V2 (thr=118, H=20)
    rb_v2, eb_v2 = cs.sim_portfolio(ctx, {"S4": ("S4_BEAR_V2", 118, 20)}, "PURE_TIME_NO_SL", "A3b")
    ra_v2, ea_v2 = cs.sim_portfolio(ctx, {"S4": ("S4_BEAR_V2", 118, 20)}, "PEAK_IN_WINDOW", "A3b")
    tr_v2 = rb_v2["trades"].copy()
    tr_v2["yr"] = tr_v2["signal_date"].str[:4]
    loyo_rows = []
    for yr in sorted(tr_v2["yr"].unique()):
        sub_in = tr_v2[tr_v2["yr"] == yr]["ret"].to_numpy(float)
        sub_out = tr_v2[tr_v2["yr"] != yr]["ret"].to_numpy(float)
        m_out = float(np.prod(1.0 + sub_out))
        sr = np.sort(sub_out)
        ex3_out = m_out / float(np.prod(np.maximum(0.05, 1.0 + np.maximum(sr[-min(3, len(sr)):], 0.0)))) if len(sr) else 1.0
        loyo_rows.append({
            "year": yr,
            "yr_n": int(len(sub_in)), "yr_wr": round(float((sub_in > 0).mean() * 100), 1),
            "yr_mean_pct": round(float(sub_in.mean() * 100), 2), "yr_mult": round(float(np.prod(1.0 + sub_in)), 3),
            "loyo_n": int(len(sub_out)), "loyo_wr": round(float((sub_out > 0).mean() * 100), 1),
            "loyo_mean_pct": round(float(sub_out.mean() * 100), 2), "loyo_mult": round(m_out, 3), "loyo_ex3": round(ex3_out, 3),
        })

    # Fold 5: Wave/Episode Block Bootstrap (gap<=25d cluster) on IS and Full 6Y
    boot_res = {}
    for scope_nm, sub_tr in [("IS", tr_v2[tr_v2["yr"] <= "2024"]), ("ALL_6Y", tr_v2)]:
        waves = []
        cur_w = []
        prev_sig = -999
        for row in sub_tr.sort_values("sig_t").itertuples(index=False):
            if cur_w and (int(row.sig_t) - prev_sig > 25):
                waves.append(np.array(cur_w, dtype=float)); cur_w = []
            cur_w.append(float(row.ret)); prev_sig = int(row.sig_t)
        if cur_w:
            waves.append(np.array(cur_w, dtype=float))
        n_w = len(waves)
        bm_list, mn_list = [], []
        for _ in range(1000):
            idx_w = rng.integers(0, n_w, size=n_w)
            samp = np.concatenate([waves[i] for i in idx_w])
            bm_list.append(float(np.prod(1.0 + samp)))
            mn_list.append(float(np.mean(samp) * 100.0))
        bma, mna = np.array(bm_list), np.array(mn_list)
        boot_res[scope_nm] = {
            "n_trades": int(len(sub_tr)), "n_waves": int(n_w),
            "mult_p5": round(float(np.percentile(bma, 5)), 3), "mult_p50": round(float(np.percentile(bma, 50)), 3),
            "mult_p95": round(float(np.percentile(bma, 95)), 3), "prob_mult_gt_1": round(float((bma > 1.0).mean() * 100.0), 1),
            "mean_p5": round(float(np.percentile(mna, 5)), 2), "mean_p50": round(float(np.percentile(mna, 50)), 2),
            "prob_mean_gt_0": round(float((mna > 0.0).mean() * 100.0), 1),
        }

    # Fold 6: Date/Wave Clustered Permutation Test (1000 random non-overlapping e4 picks matched by date cadence)
    # Precompute causal 20d net return for every buyable e4 candidate
    env = ctx["env"]
    c_b, c_s = 0.00125, 0.00175
    e4_by_ts: dict[int, list[float]] = {}
    for row in e4.itertuples(index=False):
        tk = str(row.ticker)
        if tk not in ctx["tk2m"]:
            continue
        m_idx = ctx["tk2m"][tk]; ts = int(row.ts); et = ts + 1
        if et >= env.T - 1:
            continue
        if not (env.ht[et, m_idx] and env.buy_d[et, m_idx] and np.isfinite(env.ao[et, m_idx]) and env.ao[et, m_idx] > 0):
            continue
        px_e = float(env.ao[et, m_idx]); pac_v = float(env.pac[et, m_idx])
        ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(env.ac_ff[ts, m_idx])
        if not (np.isfinite(ref_px) and ref_px > 0):
            continue
        gap = px_e / ref_px - 1.0
        if gap > 0.08 or (float(row.r20v) > 0.0 and gap > 0.05):
            continue
        xt = et + 20
        while xt < env.T and not (env.ht[xt, m_idx] and env.sell_d[xt, m_idx] and np.isfinite(env.ao[xt, m_idx]) and env.ao[xt, m_idx] > 0):
            xt += 1
        if xt < env.T:
            net_r = (float(env.ao[xt, m_idx]) * (1.0 - c_s)) / (px_e * (1.0 + c_b)) - 1.0
            e4_by_ts.setdefault(ts, []).append(net_r)

    perm_res = {}
    for scope_nm, lo_d, hi_d, sub_tr in [
        ("IS_2021_2024", "2021-01-04", "2024-12-31", tr_v2[tr_v2["yr"] <= "2024"]),
        ("ALL_2021_2026", "2021-01-04", "2026-11-27", tr_v2),
    ]:
        ts_pool = sorted([ts for ts in e4_by_ts if lo_d <= str(env.dates[ts]) <= hi_d])
        obs_mult = float(np.prod(1.0 + sub_tr["ret"].to_numpy(float)))
        obs_mean = float(sub_tr["ret"].mean() * 100.0)
        rand_mults, rand_means = [], []
        for _ in range(1000):
            # Sample non-overlapping 20d slots from random bear-US e4 days matching trade cadence
            r_rets = []
            cur_last_ex = -99
            shuffled_days = rng.permutation(ts_pool)
            # Chronological pass picking random stock on bear-US days with 20d gap, starting from random phase
            p_start = int(rng.integers(0, max(1, len(ts_pool) // 4)))
            for ts_c in ts_pool:
                if ts_c + 1 <= cur_last_ex:
                    continue
                if rng.random() > 0.28 and len(ts_pool) > 40:
                    continue
                rr = float(rng.choice(e4_by_ts[ts_c]))
                r_rets.append(rr)
                cur_last_ex = ts_c + 21
            if not r_rets:
                r_rets = [float(rng.choice(e4_by_ts[ts_pool[0]]))]
            r_arr = np.array(r_rets, dtype=float)
            rand_mults.append(float(np.prod(1.0 + r_arr)))
            rand_means.append(float(r_arr.mean() * 100.0))
        rma, rmn = np.array(rand_mults), np.array(rand_means)
        # Wave-cluster sign-flip p-value across S4_V2 bear waves
        w_logs = []
        cur_l = 0.0; prev_s = -999
        for row in sub_tr.sort_values("sig_t").itertuples(index=False):
            if cur_l != 0.0 and (int(row.sig_t) - prev_s > 25):
                w_logs.append(cur_l); cur_l = 0.0
            cur_l += float(np.log1p(row.ret)); prev_s = int(row.sig_t)
        if cur_l != 0.0:
            w_logs.append(cur_l)
        wa = np.array(w_logs, dtype=float)
        obs_w_sum = float(wa.sum())
        sf_cnt = 0
        for _ in range(2000):
            signs = rng.choice([-1.0, 1.0], size=len(wa))
            if float((wa * signs).sum()) >= obs_w_sum:
                sf_cnt += 1
        perm_res[scope_nm] = {
            "obs_mult": round(obs_mult, 3), "obs_mean_pct": round(obs_mean, 2),
            "rand_e4_mult_p50": round(float(np.median(rma)), 3), "rand_e4_mult_p95": round(float(np.percentile(rma, 95)), 3),
            "rand_e4_mean_p50": round(float(np.median(rmn)), 2),
            "perm_e4_p_mult": round(float((rma >= obs_mult).mean()), 4),
            "perm_e4_p_mean": round(float((rmn >= obs_mean).mean()), 4),
            "wave_signflip_p": round(float(sf_cnt / 2000.0), 4),
        }

    # Fold 7: CSCV / PBO across 13 tested S4 scorecard+threshold variants over S=8 half-year bear blocks
    # Blocks: 2021H1..2026H2 (combine sparse adjacent half-years into 6 balanced chronological blocks)
    blocks = [("2021-01-04", "2021-12-31"), ("2022-01-01", "2022-06-30"), ("2022-07-01", "2022-12-31"),
              ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-12-31"), ("2025-01-01", "2026-11-27")]
    grid_cfgs = [(vn, sc, th) for vn, sc, ths in [("S4_V0", "sc_v0", (116, 118, 120, 122)), ("S4_V2", "sc_v2", (114, 116, 118, 120, 122))] for th in ths]
    mat_blk = np.zeros((len(blocks), len(grid_cfgs)), dtype=float)
    for ci, (vn, sc, th) in enumerate(grid_cfgs):
        sd = _sdict_from_e4(ctx, e4, e4[sc].to_numpy(np.int32), th)
        rb_c, _ = cs.sim_portfolio(ctx, {"S4": ("CUSTOM", th, 20)}, "PURE_TIME_NO_SL", "A3b", sigs_override={"CUSTOM": sd})
        tr_c = rb_c["trades"]
        for bi, (blo, bhi) in enumerate(blocks):
            sub_b = tr_c[(tr_c["signal_date"] >= blo) & (tr_c["signal_date"] <= bhi)] if not tr_c.empty else tr_c
            mat_blk[bi, ci] = float(np.sum(np.log1p(sub_b["ret"].to_numpy(float)))) if len(sub_b) else 0.0
    pbo_cnt = 0; n_comb = 0; logits = []
    for comb in itertools.combinations(range(len(blocks)), len(blocks) // 2):
        oos_idx = [i for i in range(len(blocks)) if i not in comb]
        is_s = mat_blk[list(comb)].sum(axis=0); oos_s = mat_blk[oos_idx].sum(axis=0)
        best_c = int(np.argmax(is_s))
        rk = float(np.sum(oos_s <= oos_s[best_c])) / (len(grid_cfgs) + 1.0)
        rk = min(max(rk, 1e-4), 1.0 - 1e-4)
        logits.append(float(np.log(rk / (1.0 - rk))))
        if oos_s[best_c] < np.median(oos_s):
            pbo_cnt += 1
        n_comb += 1
    pbo_res = {"n_configs": len(grid_cfgs), "n_blocks": len(blocks), "pbo": round(pbo_cnt / max(n_comb, 1), 3),
               "median_logit": round(float(np.median(logits)), 3), "pct_v2_thr118_beat_v0_blocks": int(np.sum(mat_blk[:, 6] >= mat_blk[:, 2]))}

    return {"plateau": plateau_rows, "lofo": lofo_rows, "perturbation": pert_res,
            "loyo": loyo_rows, "bootstrap": boot_res, "permutation": perm_res, "cscv_pbo": pbo_res}


def run_cost_stress(ctx: dict, v3_spec: dict) -> list[dict]:
    rows = []
    configs = [
        ("S4_BEAR_V2_standalone", {"S4": ("S4_BEAR_V2", 118, 20)}, "A3b", "R0", None),
        ("V3_plus_S4_V2_R2", {**v3_spec, "S4": ("S4_BEAR_V2", 118, 20)}, "IDLE_FILLER", "R2", None),
        ("V3_plus_S4_V0_R2", {**v3_spec, "S4": ("S4_BEAR", 120, 20)}, "IDLE_FILLER", "R2", None),
        ("V3_plus_S4_V2_R2_skipS5aStrict", {**v3_spec, "S4": ("S4_BEAR_V2", 118, 20)}, "IDLE_FILLER", "R2", "s5a_strict"),
    ]
    for nm, sp, arb, yr, sf in configs:
        for bps in (30, 50, 80, 120):
            _, eb = cs.sim_portfolio(ctx, sp, "PURE_TIME_NO_SL", arb, rt_bps=bps, yield_rule=yr, stock_filter_col=sf, stock_filter_mode="skip")
            rows.append({
                "config": nm, "rt_bps": bps,
                "IS_mult": eb["IS"]["mult"], "IS_ex300": eb["IS"]["excess_csi300_pct"],
                "OOS_mult": eb["OOS"]["mult"], "OOS_ex300": eb["OOS"]["excess_csi300_pct"],
                "5Y_mult": eb["5Y"]["mult"], "5Y_ex300": eb["5Y"]["excess_csi300_pct"], "5Y_ex3": eb["5Y"]["ex_top3_mult"],
            })
    return rows


def verify_kline_ratios(trades_list: list[pd.DataFrame]) -> dict:
    import pyarrow.parquet as pq
    import pyarrow as pa
    all_tr = pd.concat([df for df in trades_list if not df.empty], ignore_index=True).drop_duplicates(subset=["ticker", "entry_date", "exit_date"])
    res_p6 = p6.kline_reconcile_trades(all_tr)
    need_tks = set(all_tr["ticker"].astype(str))
    dates_need = set(all_tr["entry_date"].astype(str)) | set(all_tr["exit_date"].astype(str))
    lk: dict[tuple[str, str], tuple[float, float]] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        fp = p6.PRICE_DIR / fn
        if not fp.exists():
            continue
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(need_tks) & bdf["ds"].isin(dates_need)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    lk[(str(tk_v), str(ds_v))] = (float(op_v) / float(qf_v), float(cl_v) / float(qf_v))
    pa.default_memory_pool().release_unused()
    max_ratio_diff_pct = 0.0
    checked = 0
    for r in all_tr.itertuples(index=False):
        k_in = lk.get((str(r.ticker), str(r.entry_date)))
        k_ex = lk.get((str(r.ticker), str(r.exit_date)))
        if k_in and k_ex and k_in[0] > 0 and float(r.entry_adj_px) > 0:
            ex_k = k_ex[1] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else k_ex[0]
            ratio_sim = float(r.exit_adj_px) / float(r.entry_adj_px)
            ratio_k = ex_k / k_in[0]
            diff = abs(ratio_sim - ratio_k) / max(abs(ratio_k), 1e-9) * 100.0
            max_ratio_diff_pct = max(max_ratio_diff_pct, diff)
            checked += 1
    return {"p6_kline_raw": res_p6, "ratio_checked_trades": checked,
            "max_ret_ratio_diff_pct": round(max_ratio_diff_pct, 8), "ratio_passed": max_ratio_diff_pct < 1e-3}


def run_truncation_audit(full_ctx: dict, full_results: dict[str, dict], script_path: Path) -> dict:
    cmd = [sys.executable, str(script_path), "--trunc-worker"]
    out_raw = subprocess.check_output(cmd, text=True)
    tr_data = json.loads(out_raw.strip().splitlines()[-1])

    is_mask = full_ctx["dates"] <= "2024-12-31"
    s4_v2_full_is = {str(full_ctx["dates"][ts]): [[str(full_ctx["env"].tickers[c["m"]]), int(c["score"])] for c in lst]
                     for ts, lst in full_ctx["sigs"]["S4_BEAR_V2"].items() if str(full_ctx["dates"][ts]) < "2024-12-31"}
    sig_mismatch = int(s4_v2_full_is != tr_data["s4_v2_signals"])

    max_ret_diff = 0.0
    trade_mismatches = 0
    per_cfg = {}
    for cfg_nm, full_r in full_results.items():
        fr = np.array(full_r["daily_ret"][is_mask], dtype=np.float64)
        tr_r = np.array(tr_data["daily_ret"][cfg_nm], dtype=np.float64)
        d = float(np.max(np.abs(fr - tr_r))) if len(fr) == len(tr_r) else 999.0
        max_ret_diff = max(max_ret_diff, d)
        ft = full_r["trades"]
        f_closed = [(str(r.signal_date), str(r.entry_date), str(r.exit_date), str(r.ticker), round(float(r.ret), 6))
                    for r in ft[(ft["exit_date"] <= "2024-12-31") & (ft["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)] if not ft.empty else []
        t_closed = [tuple(x) for x in tr_data["closed_trades"][cfg_nm]]
        tm = int(f_closed != t_closed)
        trade_mismatches += tm
        per_cfg[cfg_nm] = {"daily_ret_max_abs_diff": round(d, 10), "raw_max_abs_diff": d, "closed_trade_mismatch": tm}

    return {"sig_mismatch": sig_mismatch, "max_daily_ret_abs_diff": round(max_ret_diff, 10),
            "raw_max_daily_ret_abs_diff": max_ret_diff,
            "trade_mismatches": trade_mismatches, "per_cfg": per_cfg,
            "passed": (sig_mismatch == 0 and max_ret_diff < 1e-10 and trade_mismatches == 0)}
