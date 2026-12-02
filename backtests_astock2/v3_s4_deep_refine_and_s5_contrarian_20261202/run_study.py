#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Full study pipeline: Task A (S4_BEAR Phase 1-7 refinement & R0-R3 yield) +
Task B (S5a/S5b contrarian neutral hypothesis testing & Dim 3 joint overlay).
Zero edits to v3_long_term_strategy or V22.0. Pure price/volume/flow, zero accounting.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
import _core_sim as cs
import _audit_tools as at
import _report_builder as rep_b
import _p6_common as p6
import run_s4_s5_rescue as r0

V3_SPEC = {"S1": ("S1", 133, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10)}


def _trunc_cfgs(ctx: dict) -> dict[str, dict]:
    sp_v2 = {**V3_SPEC, "S4": ("S4_BEAR_V2", 118, 20)}
    sp_v0 = {**V3_SPEC, "S4": ("S4_BEAR", 120, 20)}
    return {
        "V3_BASE_B": cs.sim_portfolio(ctx, V3_SPEC, "PURE_TIME_NO_SL", "A3b")[0],
        "S4_V2_B": cs.sim_portfolio(ctx, {"S4": ("S4_BEAR_V2", 118, 20)}, "PURE_TIME_NO_SL", "A3b")[0],
        "V3_S4V2_R2_B": cs.sim_portfolio(ctx, sp_v2, "PURE_TIME_NO_SL", "IDLE_FILLER", yield_rule="R2")[0],
        "V3_S4V0_R2_B": cs.sim_portfolio(ctx, sp_v0, "PURE_TIME_NO_SL", "IDLE_FILLER", yield_rule="R2")[0],
        "V3_SKIP_S5A_B": cs.sim_portfolio(ctx, V3_SPEC, "PURE_TIME_NO_SL", "A3b", stock_filter_col="s5a_strict", stock_filter_mode="skip")[0],
        "JOINT_V3_S4V2R2_S5A_B": cs.sim_portfolio(ctx, sp_v2, "PURE_TIME_NO_SL", "IDLE_FILLER", yield_rule="R2", stock_filter_col="s5a_strict", stock_filter_mode="skip")[0],
    }


def run_trunc_worker() -> None:
    ctx_tr = cs.load_context(r0.NF_TRUNC, Path("/tmp/v3_refine_bundle_trunc"), cutoff_str="2024-12-31")
    cfgs = _trunc_cfgs(ctx_tr)
    s4_v2_sigs = {str(ctx_tr["dates"][ts]): [[str(ctx_tr["env"].tickers[c["m"]]), int(c["score"])] for c in lst]
                  for ts, lst in ctx_tr["sigs"]["S4_BEAR_V2"].items() if str(ctx_tr["dates"][ts]) < "2024-12-31"}
    closed = {}
    daily = {}
    for k, res in cfgs.items():
        daily[k] = [float(x) for x in res["daily_ret"]]
        ft = res["trades"]
        closed[k] = [
            [str(r.signal_date), str(r.entry_date), str(r.exit_date), str(r.ticker), round(float(r.ret), 6)]
            for r in ft[(ft["exit_date"] <= "2024-12-31") & (ft["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not ft.empty else []
    print(json.dumps({"s4_v2_signals": s4_v2_sigs, "daily_ret": daily, "closed_trades": closed}))


def _flatten_ev_row(section: str, name: str, mode_lbl: str, ev: dict) -> dict:
    row = {"section": section, "config": name, "mode": mode_lbl}
    for w in ("IS", "OOS", "5Y"):
        d = ev[w]
        for fld in ("n_trades", "win_rate_pct", "mean_ret_pct", "med_ret_pct", "mult", "ex_top3_mult",
                    "mdd_pct", "avg_mae_low_pct", "worst_mae_low_pct", "excess_csi300_pct", "excess_csi1000_pct",
                    "cash_days_reduced", "v3_trades_delta"):
            row[f"{w}_{fld}"] = d.get(fld)
    return row


def main() -> None:
    t0 = time.time()
    ctx = cs.load_context(r0.NF_FULL, Path("/tmp/v3_refine_bundle_full"), cutoff_str=None)

    res_v3_b, ev_v3_b = cs.sim_portfolio(ctx, V3_SPEC, "PURE_TIME_NO_SL", "A3b")
    res_v3_a, ev_v3_a = cs.sim_portfolio(ctx, V3_SPEC, "PEAK_IN_WINDOW", "A3b")

    # ========= TASK A =========
    s4_csv_rows = []
    l1_dict = {}
    l1_specs = [
        ("V3_BASE", V3_SPEC, "R0"),
        ("S1_POLICY", {"S1": V3_SPEC["S1"]}, "R0"),
        ("S2_ROTATION", {"S2": V3_SPEC["S2"]}, "R0"),
        ("S3_MAINWAVE", {"S3": V3_SPEC["S3"]}, "R0"),
        ("S4_BEAR_V0_thr120", {"S4": ("S4_BEAR", 120, 20)}, "R0"),
        ("S4_BEAR_V2_thr118", {"S4": ("S4_BEAR_V2", 118, 20)}, "R0"),
        ("S4_BEAR_V2_thr116", {"S4": ("S4_BEAR_V2", 116, 20)}, "R0"),
        ("S4_BEAR_V2_thr119", {"S4": ("S4_BEAR_V2", 119, 20)}, "R0"),
        ("S4_BEAR_V2_R1_g1c", {"S4": ("S4_BEAR_V2", 118, 20)}, "R1_g1c"),
        ("S4_BEAR_V2_R1_g1b", {"S4": ("S4_BEAR_V2", 118, 20)}, "R1_g1b"),
    ]
    for nm, sp, yr in l1_specs:
        rb, eb = cs.sim_portfolio(ctx, sp, "PURE_TIME_NO_SL", "A3b", yield_rule=yr)
        ra, ea = cs.sim_portfolio(ctx, sp, "PEAK_IN_WINDOW", "A3b", yield_rule=yr)
        l1_dict[nm] = {"B": eb, "A": ea}
        s4_csv_rows.append(_flatten_ev_row("L1_standalone", nm, "Mode_B", eb))
        s4_csv_rows.append(_flatten_ev_row("L1_standalone", nm, "Mode_A", ea))

    l2_dict = {}
    s4_trades_audit = []
    oos_s4_trades = {}
    for s4_nm, s4_key, s4_thr in [("S4_V0", "S4_BEAR", 120), ("S4_V2", "S4_BEAR_V2", 118)]:
        sp = {**V3_SPEC, "S4": (s4_key, s4_thr, 20)}
        for arb, yrs in [("IDLE_FILLER", ("R0", "R1_g1c", "R1_g1b", "R1_g1c_rot", "R2", "R3")),
                         ("A3b", ("R0", "R2", "R3"))]:
            for yr in yrs:
                lbl = f"V3_{s4_nm}_{arb}_{yr}"
                rb, eb = cs.sim_portfolio(ctx, sp, "PURE_TIME_NO_SL", arb, yield_rule=yr, base_res=res_v3_b)
                ra, ea = cs.sim_portfolio(ctx, sp, "PEAK_IN_WINDOW", arb, yield_rule=yr, base_res=res_v3_a)
                l2_dict[lbl] = {"B": eb, "A": ea}
                s4_csv_rows.append(_flatten_ev_row(f"L2_{arb}", lbl, "Mode_B", eb))
                s4_csv_rows.append(_flatten_ev_row(f"L2_{arb}", lbl, "Mode_A", ea))
                if arb == "IDLE_FILLER" and yr in ("R0", "R1_g1c", "R2", "R3"):
                    s4_trades_audit.append(rb["trades"])
                    oos_s4_trades[lbl] = rb["trades"][(rb["trades"]["orig_strat"] == "S4") & (rb["trades"]["signal_date"] >= "2025-01-01")][
                        ["signal_date", "exit_date", "hold_days", "ticker", "name", "score", "ret_pct", "exit_reason"]
                    ].to_dict(orient="records")

    timing_path = at.run_timing_horizon_and_path(ctx)
    seven_fold = at.run_7fold_small_sample_audit(ctx)
    cost_stress = at.run_cost_stress(ctx, V3_SPEC)
    pd.DataFrame(s4_csv_rows).to_csv(OUT_DIR / "s4_refinement_results.csv", index=False)
    # ========= TASK B =========
    s5_csv_rows = []
    # 1) Candidate-level stats per strategy & IS/OOS
    env = ctx["env"]
    rows_c = []
    for st_k in ("S1", "S2", "S3"):
        thr_v, H_k = V3_SPEC[st_k][1], V3_SPEC[st_k][2]
        for ts_i, lst in ctx["sigs"][st_k].items():
            per = "IS" if str(env.dates[ts_i]) <= "2024-12-31" else "OOS"
            for c in lst:
                if c["score"] < thr_v or c["rank"] > 3 or not c["buyable_next"]:
                    continue
                m = c["m"]; et = ts_i + 1; xt = et + H_k
                while xt < env.T and not (env.ht[xt, m] and env.sell_d[xt, m] and float(env.ao[xt, m]) > 0):
                    xt += 1
                if xt >= env.T:
                    continue
                ret_h = (float(env.ao[xt, m]) * (1.0 - 0.00175)) / (float(env.ao[et, m]) * (1.0 + 0.00125)) - 1.0
                tgs = ctx["v3_tags"].get((ts_i, m), {})
                rows_c.append({
                    "strat": st_k, "period": per, "rank": c["rank"], "ret_h": ret_h,
                    **{k: bool(tgs.get(k, False)) for k in ("s5a_strict", "s5a_med", "s5a_loose", "s5a_sb", "s5b_res", "s5b_ca", "s5b_sig")},
                    "res_sw2_ge5": int(ctx["cnts"]["res_sw2_str"][ts_i]) >= 5,
                    "s5a_sb_ge8": int(ctx["cnts"]["s5a_sb"][ts_i]) >= 8,
                })
    cdf = pd.DataFrame(rows_c)
    cand_stats = []
    for tag, rk_lim in [("s5a_strict", 3), ("s5a_med", 3), ("s5a_loose", 3), ("s5b_res", 3), ("s5b_ca", 3), ("res_sw2_ge5", 1), ("s5a_sb_ge8", 1)]:
        for st_k in ("S2", "S3"):
            for per in ("IS", "OOS"):
                sub = cdf[(cdf["strat"] == st_k) & (cdf["period"] == per) & (cdf["rank"] <= rk_lim)]
                h = sub[sub[tag]]; ms_df = sub[~sub[tag]]
                hm = float(h["ret_h"].mean() * 100.0) if len(h) else 0.0
                mm = float(ms_df["ret_h"].mean() * 100.0) if len(ms_df) else 0.0
                cand_stats.append({
                    "tag": tag, "strat": st_k, "period": per, "hit_n": int(len(h)), "hit_mean_pct": round(hm, 2),
                    "hit_wr_pct": round(float((h["ret_h"] > 0).mean() * 100.0), 1) if len(h) else 0.0,
                    "miss_n": int(len(ms_df)), "miss_mean_pct": round(mm, 2),
                    "miss_wr_pct": round(float((ms_df["ret_h"] > 0).mean() * 100.0), 1) if len(ms_df) else 0.0,
                    "spread_pp": round(hm - mm, 2),
                })

    # 2) Dim 1 Stock-level filters on V3_BASE + standalone S2/S3/S1
    dim1_hi = {}
    for col in ("s5a_strict", "s5a_strict_ddwide", "s5a_strict_reig13", "s5a_strict_nos2d", "s5a_med", "s5a_loose", "s5a_sb", "s5b_res", "s5b_ca", "s5b_sig"):
        _, eb_sk = cs.sim_portfolio(ctx, V3_SPEC, "PURE_TIME_NO_SL", "A3b", stock_filter_col=col, stock_filter_mode="skip", base_res=res_v3_b)
        _, ea_sk = cs.sim_portfolio(ctx, V3_SPEC, "PEAK_IN_WINDOW", "A3b", stock_filter_col=col, stock_filter_mode="skip", base_res=res_v3_a)
        s5_csv_rows.append(_flatten_ev_row("Dim1_V3_SKIP", f"SKIP_{col}", "Mode_B", eb_sk))
        s5_csv_rows.append(_flatten_ev_row("Dim1_V3_SKIP", f"SKIP_{col}", "Mode_A", ea_sk))
        if col in ("s5a_strict", "s5a_strict_ddwide", "s5a_med", "s5a_loose", "s5b_res", "s5b_ca"):
            dim1_hi[f"V3_SKIP_{col}"] = {"B": eb_sk, "A": ea_sk}
        if col in ("s5a_strict", "s5a_med", "s5a_loose", "s5b_res"):
            for pen in (5, 10, 15, 25):
                _, eb_p = cs.sim_portfolio(ctx, V3_SPEC, "PURE_TIME_NO_SL", "A3b", stock_filter_col=col, stock_filter_mode="pen", stock_pen=pen, base_res=res_v3_b)
                s5_csv_rows.append(_flatten_ev_row("Dim1_V3_PEN", f"PEN{pen}_{col}", "Mode_B", eb_p))
            for st_k in ("S2", "S3"):
                sp_k = {st_k: V3_SPEC[st_k]}
                rb0, _ = cs.sim_portfolio(ctx, sp_k, "PURE_TIME_NO_SL", "A3b")
                ra0, _ = cs.sim_portfolio(ctx, sp_k, "PEAK_IN_WINDOW", "A3b")
                _, ebs = cs.sim_portfolio(ctx, sp_k, "PURE_TIME_NO_SL", "A3b", stock_filter_col=col, stock_filter_mode="skip", base_res=rb0)
                _, eas = cs.sim_portfolio(ctx, sp_k, "PEAK_IN_WINDOW", "A3b", stock_filter_col=col, stock_filter_mode="skip", base_res=ra0)
                s5_csv_rows.append(_flatten_ev_row(f"Dim1_{st_k}_SKIP", f"{st_k}_SKIP_{col}", "Mode_B", ebs))
                s5_csv_rows.append(_flatten_ev_row(f"Dim1_{st_k}_SKIP", f"{st_k}_SKIP_{col}", "Mode_A", eas))
                if col == "s5a_strict" and st_k == "S2":
                    dim1_hi["S2_ONLY_SKIP_s5a_strict"] = {"B": ebs, "A": eas}

    # 3) Dim 2 Market/Style-level filters
    cnts = ctx["cnts"]
    mkt_cfgs = [
        ("resSw2_ge4_pauseAll", lambda ts, f: "pause" if cnts["res_sw2_str"][ts] >= 4 else "ok", ("S1", "S2", "S3")),
        ("resSw2_ge5_pauseAll", lambda ts, f: "pause" if cnts["res_sw2_str"][ts] >= 5 else "ok", ("S1", "S2", "S3")),
        ("resSw2_ge5_pauseS2S3", lambda ts, f: "pause" if cnts["res_sw2_str"][ts] >= 5 else "ok", ("S2", "S3")),
        ("resSw2_ge5_boost8", lambda ts, f: ("boost", 8) if cnts["res_sw2_str"][ts] >= 5 else "ok", ("S2", "S3")),
        ("resSw2_ge6_pauseS2S3", lambda ts, f: "pause" if cnts["res_sw2_str"][ts] >= 6 else "ok", ("S2", "S3")),
        ("s5bCnt_ge5_pauseS2S3", lambda ts, f: "pause" if cnts["s5b_e5b"][ts] >= 5 else "ok", ("S2", "S3")),
        ("s5bCnt_ge10_pauseS2S3", lambda ts, f: "pause" if cnts["s5b_e5b"][ts] >= 10 else "ok", ("S2", "S3")),
        ("s5aW2_ge2_pauseS2S3", lambda ts, f: "pause" if cnts["s5a_w2"][ts] >= 2 else "ok", ("S2", "S3")),
        ("s5aMed_ge8_pauseS2S3", lambda ts, f: "pause" if cnts["s5a_med"][ts] >= 8 else "ok", ("S2", "S3")),
        ("s5aSb_ge6_pauseS2S3", lambda ts, f: "pause" if cnts["s5a_sb"][ts] >= 6 else "ok", ("S2", "S3")),
        ("s5aSb_ge8_pauseS2S3", lambda ts, f: "pause" if cnts["s5a_sb"][ts] >= 8 else "ok", ("S2", "S3")),
        ("s5aSb_ge10_pauseS2S3", lambda ts, f: "pause" if cnts["s5a_sb"][ts] >= 10 else "ok", ("S2", "S3")),
        ("s5aSb_ge12_pauseS2S3", lambda ts, f: "pause" if cnts["s5a_sb"][ts] >= 12 else "ok", ("S2", "S3")),
    ]
    dim2_hi = {}
    for mnm, fn, fams in mkt_cfgs:
        _, ebm = cs.sim_portfolio(ctx, V3_SPEC, "PURE_TIME_NO_SL", "A3b", mkt_rule_fn=fn, mkt_target_fams=fams, base_res=res_v3_b)
        _, eam = cs.sim_portfolio(ctx, V3_SPEC, "PEAK_IN_WINDOW", "A3b", mkt_rule_fn=fn, mkt_target_fams=fams, base_res=res_v3_a)
        s5_csv_rows.append(_flatten_ev_row("Dim2_MKT", mnm, "Mode_B", ebm))
        s5_csv_rows.append(_flatten_ev_row("Dim2_MKT", mnm, "Mode_A", eam))
        if mnm in ("resSw2_ge5_pauseS2S3", "s5bCnt_ge5_pauseS2S3", "s5aW2_ge2_pauseS2S3", "s5aSb_ge8_pauseS2S3", "s5aSb_ge10_pauseS2S3"):
            dim2_hi[mnm] = {"B": ebm, "A": eam}

    # 4) Dim 3 Joint Overlay
    sp_v2 = {**V3_SPEC, "S4": ("S4_BEAR_V2", 118, 20)}
    sp_v0 = {**V3_SPEC, "S4": ("S4_BEAR", 120, 20)}
    dim3_dict = {}
    joint_trades_audit = []
    for jnm, sp, arb, yr, sf, sm in [
        ("V3_BASE", V3_SPEC, "A3b", "R0", None, "skip"),
        ("V3_SKIP_s5a_strict", V3_SPEC, "A3b", "R0", "s5a_strict", "skip"),
        ("V3_S4V2_R2", sp_v2, "IDLE_FILLER", "R2", None, "skip"),
        ("V3_S4V2_R2_SKIP_s5a_strict", sp_v2, "IDLE_FILLER", "R2", "s5a_strict", "skip"),
        ("V3_S4V2_R2_PEN10_s5a_strict", sp_v2, "IDLE_FILLER", "R2", "s5a_strict", "pen"),
        ("V3_S4V0_R2_SKIP_s5a_strict", sp_v0, "IDLE_FILLER", "R2", "s5a_strict", "skip"),
    ]:
        rbj, ebj = cs.sim_portfolio(ctx, sp, "PURE_TIME_NO_SL", arb, yield_rule=yr, stock_filter_col=sf, stock_filter_mode=sm, stock_pen=10, base_res=res_v3_b)
        raj, eaj = cs.sim_portfolio(ctx, sp, "PEAK_IN_WINDOW", arb, yield_rule=yr, stock_filter_col=sf, stock_filter_mode=sm, stock_pen=10, base_res=res_v3_a)
        dim3_dict[jnm] = {"B": ebj, "A": eaj}
        s5_csv_rows.append(_flatten_ev_row("Dim3_Joint", jnm, "Mode_B", ebj))
        s5_csv_rows.append(_flatten_ev_row("Dim3_Joint", jnm, "Mode_A", eaj))
        joint_trades_audit.append(rbj["trades"])

    pd.DataFrame(s5_csv_rows).to_csv(OUT_DIR / "s5_contrarian_results.csv", index=False)

    # ========= AUDITS =========
    trunc_res = at.run_truncation_audit(ctx, _trunc_cfgs(ctx), Path(__file__).resolve())
    kline_res = at.verify_kline_ratios([res_v3_b["trades"]] + s4_trades_audit + joint_trades_audit)
    rss_mb = cs.peak_rss_mb()

    summary = {
        "meta": {"elapsed_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb},
        "task_a": {
            "layer1_standalone": l1_dict, "layer2_merge_yield": l2_dict,
            "oos_s4_trades_compare": oos_s4_trades, "timing_horizon_and_path": timing_path,
            "seven_fold_audit": seven_fold, "cost_stress": cost_stress,
        },
        "task_b": {
            "cand_stats": cand_stats, "dim1_highlights": dim1_hi,
            "dim2_highlights": dim2_hi, "dim3_joint": dim3_dict,
        },
        "audits": {"truncation_20241231": trunc_res, "kline_reconcile": kline_res, "peak_rss_mb": rss_mb},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    rep_b.write_report(OUT_DIR, summary)
    hyg = r0.verify_docs_hygiene(OUT_DIR)
    summary["audits"]["doc_hygiene"] = hyg
    (OUT_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    sta = p6.run_static_audit(OUT_DIR)
    summary["audits"]["static_audit"] = sta
    print(f"DONE in {summary['meta']['elapsed_sec']}s | RSS={rss_mb}MB | trunc={trunc_res['passed']} (max_diff={trunc_res['max_daily_ret_abs_diff']}) | kline_ratio={kline_res['ratio_passed']} ({kline_res['max_ret_ratio_diff_pct']}%) | static={sta['forbidden_hits_count']} | hygiene={hyg['violations']}")


if __name__ == "__main__":
    if "--trunc-worker" in sys.argv:
        run_trunc_worker()
    else:
        main()
