#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD051 Step 3: Scorecard Modes 1-3 + V20/V21/V22 Combined Portfolio Backtest + Micro Case Forensics."""

import gc
import json
import math
import os
import pickle
import resource
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
P2_V22 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p2_rd049_falsekill_audit"
OUT_DIR = f"{SIM}/backtests_astock2/rd051_self_pattern_memory_6strat_20261127"

for p in (OUT_DIR, RD038, RD049, P2_V22):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import step2_targeted_rescue_and_truncation as p2s
import _rd051_loader as ld
import _rd051_scorecards as sc


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def clone_cache_with_deltas(
    cache: dict,
    deltas: dict[str, np.ndarray],
    apply_20cm_on: str = "both",  # 'v20_only', 'v21_only', 'both'
) -> dict:
    """Safely deep-copy mutable score arrays in cache and overlay RD051 deltas."""
    c2 = {
        **cache,
        "pools_ext": {k: v.copy() for k, v in cache["pools_ext"].items()},
        "sc20_aligned": {k: v.copy() for k, v in cache["sc20_aligned"].items()},
        "other5_variants": {
            st: {vn: {"score": vc["score"].copy(), "mask": vc["mask"].copy() if vc["mask"] is not None else None}
                 for vn, vc in vd.items()}
            for st, vd in cache["other5_variants"].items()
        },
    }
    for st, dvec in deltas.items():
        if dvec is None or not np.any(dvec != 0.0):
            continue
        if st == "20cm":
            if apply_20cm_on in ("v20_only", "both"):
                c2["pools_ext"]["20cm"]["orig_score"] = c2["pools_ext"]["20cm"]["orig_score"].to_numpy(float) + dvec
            if apply_20cm_on in ("v21_only", "both"):
                for k20 in ("stack_c50_avg", "blend_c50_half"):
                    if k20 in c2["sc20_aligned"]:
                        c2["sc20_aligned"][k20] = c2["sc20_aligned"][k20] + dvec
        else:
            c2["pools_ext"][st]["orig_score"] = c2["pools_ext"][st]["orig_score"].to_numpy(float) + dvec
            if st in c2["other5_variants"]:
                for vn, vc in c2["other5_variants"][st].items():
                    vc["score"] = vc["score"] + dvec
    return c2


def eval_portfolio_windows(sim_res: dict, cache: dict, ref_dr_wf: np.ndarray | None = None, ref_dr_5y: np.ndarray | None = None) -> dict:
    cal_5y = cache["cal_5y"]
    bench = cache["bench_5y"]
    csi = bench["csi300_daily_ret"].to_numpy(float)
    ew = bench["alla_ew_daily_ret"].to_numpy(float)
    dr_5y = sim_res["dr_5y"]
    tr_df = sim_res["trades_df"]

    wins = [
        ("FULL_5Y", "2021-11-16", "2026-11-16"),
        ("IS_2124", "2021-11-16", "2024-12-31"),
        ("WF_2326", "2023-01-03", "2026-11-16"),
        ("Y2025_2026", "2025-01-01", "2026-11-16"),
        ("Y2026", "2026-01-01", "2026-11-16"),
    ]
    out = {}
    for wn, sdt, edt in wins:
        pos = [i for i, d in enumerate(cal_5y) if sdt <= d <= edt]
        dw = dr_5y[pos]
        c3 = csi[pos]
        m = cm49.compute_window_metrics(dr_5y, tr_df, cal_5y, sdt, edt)
        sub = tr_df[tr_df["buy_date"].between(sdt, edt)] if not tr_df.empty else tr_df
        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([])
        sr = np.sort(rets)
        ex5 = float(np.prod(1.0 + sr[:-5])) if len(rets) > 5 else 1.0
        c3_pct = (float(np.prod(1.0 + c3)) - 1.0) * 100.0
        nav = m["nav"]
        m["ex_top5_nav"] = round(ex5, 4)
        m["excess_csi300_pp"] = round((nav - 1.0) * 100.0 - c3_pct, 2)
        out[wn] = m

    # Paired t vs reference
    import scipy.stats as stats
    paired = {}
    for tag, d_cur, d_ref in [("wf", sim_res["dr_wf"], ref_dr_wf), ("5y", dr_5y, ref_dr_5y)]:
        if d_ref is None:
            paired[tag] = {"t": 0.0, "p": 1.0, "n_diff": 0}
            continue
        dd = d_cur - d_ref
        sd = float(np.std(dd, ddof=1))
        t_v = float(np.mean(dd) / (sd / math.sqrt(len(dd)))) if sd > 1e-12 else 0.0
        p_v = float(2.0 * stats.t.sf(abs(t_v), df=len(dd) - 1)) if sd > 1e-12 else 1.0
        paired[tag] = {"t": round(t_v, 3), "p": round(p_v, 4), "n_diff": int((np.abs(dd) > 1e-12).sum())}
    out["paired"] = paired
    return out


def extract_micro_case_studies(feat_df: pd.DataFrame) -> list[dict]:
    """Select 8 concrete real stock-trades (4 Good Gene winners + 4 Repeat Scumbag losers) with exact prior history."""
    df = feat_df[feat_df["is_pass_official"] == 1].copy()
    cases = []

    # Pick representative good-gene winners and scumbag losers across strategies
    picks = []
    # 1-2: 20cm Good Gene winner vs Scumbag loser (OOS 2025-2026 preferred)
    g20 = df[(df["strategy"] == "20cm") & (df["same_scene_n"] >= 3)]
    if not g20.empty:
        w20 = g20[(g20["bd"] >= "2025-01-01") & (g20["same_scene_t1_ret"] > 0.02) & (g20["net_ret_030"] > 0.05)].sort_values("net_ret_030", ascending=False)
        l20 = g20[(g20["bd"] >= "2025-01-01") & (g20["same_scene_damian_rate"] >= 0.40) & (g20["net_ret_030"] < -0.05)].sort_values("net_ret_030")
        if not w20.empty: picks.append(("20cm_GoodGene_Win", w20.iloc[0]))
        if not l20.empty: picks.append(("20cm_Scumbag_Loss", l20.iloc[0]))

    # 3-4: 1to2 Good KNN1/SameScene winner vs Scumbag loser
    g12 = df[(df["strategy"] == "1to2") & (df["same_scene_n"] >= 5)]
    if not g12.empty:
        w12 = g12[(g12["bd"] >= "2025-01-01") & (g12["knn1_k5_t0_intr"] > 0.01) & (g12["net_ret_030"] > 0.05)].sort_values("net_ret_030", ascending=False)
        l12 = g12[(g12["bd"] >= "2025-01-01") & (g12["same_scene_damian_rate"] >= 0.30) & (g12["net_ret_030"] < -0.05)].sort_values("net_ret_030")
        if not w12.empty: picks.append(("1to2_GoodGene_Win", w12.iloc[0]))
        if not l12.empty: picks.append(("1to2_Scumbag_Loss", l12.iloc[0]))

    # 5-6: 2to3 / 3to4
    g23 = df[(df["strategy"] == "2to3") & (df["same_scene_n"] >= 3)]
    if not g23.empty:
        w23 = g23[(g23["same_scene_t1_ret"] > 0.02) & (g23["net_ret_030"] > 0.10)].sort_values("net_ret_030", ascending=False)
        l23 = g23[(g23["same_scene_damian_rate"] >= 0.40) & (g23["net_ret_030"] < -0.05)].sort_values("net_ret_030")
        if not w23.empty: picks.append(("2to3_GoodGene_Win", w23.iloc[0]))
        if not l23.empty: picks.append(("2to3_Scumbag_Loss", l23.iloc[0]))

    g34 = df[(df["strategy"] == "3to4") & (df["same_scene_n"] >= 3)]
    if not g34.empty:
        w34 = g34[(g34["bd"] >= "2025-01-01") & (g34["hist_zt_lianban_rate"] <= 0.30) & (g34["net_ret_030"] > 0.15)].sort_values("net_ret_030", ascending=False)
        l34 = g34[(g34["bd"] >= "2025-01-01") & (g34["hist_zt_lianban_rate"] >= 0.25) & (g34["net_ret_030"] < -0.05)].sort_values("net_ret_030")
        if not w34.empty: picks.append(("3to4_AntiCrowd_Win", w34.iloc[0]))
        if not l34.empty: picks.append(("3to4_HighLianban_Loss", l34.iloc[0]))

    # Load daily bars ONLY for those <=8 picked codes to print exact prior analog event dates
    pick_codes = sorted({r["c6"] for _, r in picks})
    ipo_map = ld.load_ipo_min_dates(pick_codes)
    st_set = ld.load_st_set()
    sdata, _ = ld.load_chunk_daily_bars(pick_codes, ipo_map, st_set)
    import _rd051_features as ft

    for tag, r in picks:
        s = sdata[r["c6"]]
        dts_i = s["dts_int"]
        bd_int = int(r["bd"].replace("-", ""))
        idx_T = int(np.searchsorted(dts_i, bd_int))
        sc_idxs = ft._same_scene_indices(r["strategy"], s)
        sc_past = sc_idxs[sc_idxs <= idx_T - 2]
        hist_events = []
        for idx_h in sc_past[-5:]:
            dt_h = str(dts_i[idx_h])
            dt_fmt = f"{dt_h[:4]}-{dt_h[4:6]}-{dt_h[6:8]}"
            t0_r = float(s["ac"][idx_h] / s["ao"][idx_h] - 1.0)
            t1_r = float(s["ac"][idx_h + 1] / s["ao"][idx_h] - 1.0)
            hist_events.append({
                "date": dt_fmt,
                "t0_intraday_pct": round(t0_r * 100.0, 2),
                "t1_buy_ret_pct": round(t1_r * 100.0, 2),
                "hit_zt_t0": bool(s["is_zt"][idx_h]),
            })
        cases.append({
            "case_tag": tag,
            "strategy": r["strategy"],
            "code": str(r["c6"]).zfill(6),
            "name": str(r["name"]),
            "buy_date": r["bd"],
            "v20_score": round(float(r["v20_score"]), 1),
            "oh_zt_cnt_1y": int(r["oh_zt_cnt_1y"]),
            "hist_zt_lianban_pct": round(float(r["hist_zt_lianban_rate"]) * 100.0, 1) if pd.notna(r["hist_zt_lianban_rate"]) else None,
            "same_scene_n": int(r["same_scene_n"]),
            "same_scene_t1_ret_pct": round(float(r["same_scene_t1_ret"]) * 100.0, 2) if pd.notna(r["same_scene_t1_ret"]) else None,
            "same_scene_damian_pct": round(float(r["same_scene_damian_rate"]) * 100.0, 1) if pd.notna(r["same_scene_damian_rate"]) else None,
            "knn1_t0_intr_pct": round(float(r["knn1_k5_t0_intr"]) * 100.0, 2) if pd.notna(r["knn1_k5_t0_intr"]) else None,
            "knn2_t1_ret_pct": round(float(r["knn2_k5_t1_ret"]) * 100.0, 2) if pd.notna(r["knn2_k5_t1_ret"]) else None,
            "actual_t0_intraday_pct": round(float(r["t0_intraday_ret"]) * 100.0, 2),
            "actual_net_ret_030_pct": round(float(r["net_ret_030"]) * 100.0, 2),
            "last_up_to_5_same_scene_events": hist_events,
        })
    return cases


def main():
    t0 = time.time()
    print("[Step 3.1] Loading RD038 cache, RD049 2D regime, and RD051 PIT features ...", flush=True)
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    feat_df = pd.read_parquet(f"{OUT_DIR}/rd051_self_pattern_features_pit.parquet")

    print("[Step 3.2] Running Standalone Mode 1 / Mode 2 / Mode 3 WF & 2024-12-31 truncation proof ...", flush=True)
    sc_res = sc.run_all_standalone_and_wf(cache, feat_df)
    sc_res["mode1_df"].to_csv(f"{OUT_DIR}/rd051_step3_mode1_standalone.csv", index=False, encoding="utf-8-sig")
    sc_res["mode2_df"].to_csv(f"{OUT_DIR}/rd051_step3_mode2_edge_promote.csv", index=False, encoding="utf-8-sig")
    sc_res["mode3_df"].to_csv(f"{OUT_DIR}/rd051_step3_mode3_wf_standalone.csv", index=False, encoding="utf-8-sig")
    print("  [Mode 3 Standalone WF Summary]:")
    print(sc_res["mode3_df"][["strategy", "wf_start", "base_wf_nav", "wf_nav", "base_oos_nav", "oos_nav", "base_y26_nav", "y26_nav"]].to_string(index=False))

    # Build V20, V21, V22_2D, V22_P2 portfolio variants
    print("\n[Step 3.3] Running Portfolio Integration across V20, V21, V22_RD049_2D, and V22_P2_Rescue ...", flush=True)
    d_wf_all = sc_res["wf_deltas"]
    d_wf_20only = {"20cm": d_wf_all["20cm"]}
    d_m1_all = sc_res["mode1_locked_deltas"]
    d_m1_20only = {"20cm": d_m1_all["20cm"]}
    d_m2_all = sc_res["mode2_deltas"]
    d_m2_20only = {"20cm": d_m2_all["20cm"]}

    cfg_v20_clean82 = {**cm49.CFG_V20, "s20": "base_82_clean"}

    def _run_sys(sys_name: str, c_in: dict):
        if sys_name == "V20_76":
            return eng.run_bundle_sim(c_in, cm49.CFG_V20, fee_mode="030")
        if sys_name == "V20_S82":
            return eng.run_bundle_sim(c_in, cfg_v20_clean82, fee_mode="030")
        if sys_name == "V21":
            return eng.run_bundle_sim(c_in, cm49.CFG_V21, fee_mode="030")
        if sys_name == "V22_2D":
            c_rd = cm49.apply_rd049_filter(c_in, reg_idx, mode="tier", d_l4=12.0, d_l3=9.0, d_l2=9.0, af03_weak=True, pry_cold=True)
            return eng.run_bundle_sim(c_rd, cm49.CFG_V21, fee_mode="030")
        if sys_name == "V22_P2":
            c_p2 = p2s.apply_rescue_filter(c_in, reg_idx, pos_cut=0.50, pry_mkt_cut=50.0, pry_dt_climax=100.0)
            return eng.run_bundle_sim(c_p2, cm49.CFG_V21, fee_mode="030")
        raise ValueError(sys_name)

    port_rows = []
    trade_diffs_all = []
    for sys_nm in ("V20_76", "V20_S82", "V21", "V22_2D", "V22_P2"):
        sim_b = _run_sys(sys_nm, cache)
        ev_b = eval_portfolio_windows(sim_b, cache)
        ref_wf, ref_5y = sim_b["dr_wf"], sim_b["dr_5y"]
        base_tr = sim_b["trades_df"]
        kb = {(r.buy_date, r.code, r.strategy): r for r in base_tr.itertuples(index=False)}

        variants = [
            ("BASE", {}),
            ("M1_ISLocked_20cmOnly", d_m1_20only),
            ("M1_ISLocked_All6", d_m1_all),
            ("M2_EdgePromote_20cm", d_m2_20only),
            ("M2_EdgePromote_All6", d_m2_all),
            ("M3_WF_20cmOnly", d_wf_20only),
            ("M3_WF_All6", d_wf_all),
        ]
        for v_nm, d_dict in variants:
            if v_nm == "BASE":
                sim_v, ev_v = sim_b, ev_b
            else:
                c_mod = clone_cache_with_deltas(cache, d_dict, apply_20cm_on="both")
                sim_v = _run_sys(sys_nm, c_mod)
                ev_v = eval_portfolio_windows(sim_v, cache, ref_dr_wf=ref_wf, ref_dr_5y=ref_5y)
                kn = {(r.buy_date, r.code, r.strategy): r for r in sim_v["trades_df"].itertuples(index=False)}
                for k in sorted(set(kb) - set(kn)):
                    rb = kb[k]
                    trade_diffs_all.append({"system": sys_nm, "variant": v_nm, "diff": "REMOVED", "buy_date": rb.buy_date, "code": rb.code, "name": rb.name, "strategy": rb.strategy, "ret_pct": round(float(rb.net_ret) * 100.0, 2)})
                for k in sorted(set(kn) - set(kb)):
                    rn = kn[k]
                    trade_diffs_all.append({"system": sys_nm, "variant": v_nm, "diff": "ADDED", "buy_date": rn.buy_date, "code": rn.code, "name": rn.name, "strategy": rn.strategy, "ret_pct": round(float(rn.net_ret) * 100.0, 2)})

            for wn in ("FULL_5Y", "IS_2124", "WF_2326", "Y2025_2026", "Y2026"):
                mw = ev_v[wn]
                port_rows.append({
                    "system": sys_nm, "variant": v_nm, "window": wn,
                    "n": mw["n"], "wr_pct": mw["wr_pct"], "plr": mw["plr"], "mean_pct": mw["mean_pct"],
                    "nav": mw["nav"], "ex_top5_nav": mw["ex_top5_nav"],
                    "sharpe": mw["sharpe"], "mdd_pct": mw["mdd_pct"], "calmar": mw["calmar"],
                    "excess_csi300_pp": mw["excess_csi300_pp"],
                    "paired_t_wf": ev_v["paired"]["wf"]["t"], "paired_p_wf": ev_v["paired"]["wf"]["p"],
                    "n_diff_days_wf": ev_v["paired"]["wf"]["n_diff"],
                })

    port_df = pd.DataFrame(port_rows)
    port_df.to_csv(f"{OUT_DIR}/rd051_step3_portfolio_compare.csv", index=False, encoding="utf-8-sig")
    if trade_diffs_all:
        pd.DataFrame(trade_diffs_all).to_csv(f"{OUT_DIR}/rd051_step3_portfolio_trade_diffs.csv", index=False, encoding="utf-8-sig")

    print("\n  [Portfolio Comparison WF_2326 & Y2025_2026]:")
    sub_p = port_df[port_df["window"].isin(["WF_2326", "Y2025_2026"])]
    print(sub_p[["system", "variant", "window", "n", "wr_pct", "nav", "ex_top5_nav", "sharpe", "mdd_pct", "paired_t_wf", "paired_p_wf"]].to_string(index=False))

    print("\n[Step 3.4] Extracting 8 Micro Stock Case Studies ...", flush=True)
    cases = extract_micro_case_studies(feat_df)
    def _jdef(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        return str(o)
    with open(f"{OUT_DIR}/rd051_step3_micro_cases.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2, default=_jdef)

    audit = {
        "task": "RD051 Step 3 Scorecard & V20/V21/V22 Portfolio Backtest",
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "d12_yfinance_imported": False,
        "mode1_is_locked": {
            st: {
                "rule": v["rule"], "w": v["w"], "n_chg_is": v["n_chg_is"], "locked_improved": v["locked_improved"],
                "is_nav": v["wm"]["IS_2124"]["nav"], "oos_nav": v["wm"]["OOS_2526"]["nav"], "y26_nav": v["wm"]["Y2026"]["nav"],
            }
            for st, v in sc_res["mode1_locked_info"].items()
        },
        "mode3_wf_truncation_2024_12_31": sc_res["wf_trunc_audit"],
        "micro_cases_count": len(cases),
    }
    with open(f"{OUT_DIR}/rd051_step3_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2, default=_jdef)

    print(f"[STEP 3 DONE in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB]")


if __name__ == "__main__":
    main()
