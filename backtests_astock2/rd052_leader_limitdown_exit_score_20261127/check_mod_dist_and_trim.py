#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD052-B Addendum (Buwen Mandate):
Trade-Level Modification Distribution & Leave-Worst-K / Two-Sided Trim Audit
across S1, S2, S3, 7-Strategy Official Pool (1,195), and V22_Champion_7Strat (1-Slot & 2-Slot).
Appends `check5_mod_dist_and_leave_worst_trim` to `rd052_redteam_audit.json`.
Zero yfinance (D12). Zero edits to V20/V21/V22 production files.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
P1A = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual"
P3 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"

for p in (OUT_DIR, RD038, RD049, P1A, P3):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd049_common as cm49
import _v22_engine as v22
import step3_exit_scorecard_and_portfolio_sim as s3
import step4_4to5_and_v22_full7_audit as s4


def dist_and_trim_stats(deltas_pp: np.ndarray, names: list[str] | None = None, orig_ret: np.ndarray | None = None) -> dict:
    """Compute full distribution & leave-worst-(1,2,3,5) + two-sided(2,2) trimmed metrics."""
    n = int(len(deltas_pp))
    if n == 0:
        return {"n_mod": 0}
    order = np.argsort(deltas_pp)  # ascending: worst first
    d_sorted = deltas_pp[order]
    n_better = int((deltas_pp > 1e-6).sum())
    n_worse = int((deltas_pp < -1e-6).sum())
    n_flat = n - n_better - n_worse

    def _sub(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {"n": 0, "mean_pp": None, "med_pp": None, "better_pct": None}
        return {
            "n": int(len(arr)),
            "mean_pp": round(float(arr.mean()), 2),
            "med_pp": round(float(np.median(arr)), 2),
            "better_pct": round(float((arr > 1e-6).mean() * 100.0), 1),
        }

    out = {
        "n_mod": n,
        "better_cnt": n_better,
        "worse_cnt": n_worse,
        "flat_cnt": n_flat,
        "better_pct": round(n_better / n * 100.0, 1),
        "worse_pct": round(n_worse / n * 100.0, 1),
        "mean_delta_pp": round(float(deltas_pp.mean()), 2),
        "median_delta_pp": round(float(np.median(deltas_pp)), 2),
        "min_delta_pp": round(float(d_sorted[0]), 2),
        "max_delta_pp": round(float(d_sorted[-1]), 2),
        "worst1_name": names[int(order[0])] if names else "",
        "worst2_name": names[int(order[1])] if (names and n >= 2) else "",
        "best1_name": names[int(order[-1])] if names else "",
        "leave_worst_1": _sub(d_sorted[1:]) if n > 1 else {"n": 0},
        "leave_worst_2": _sub(d_sorted[2:]) if n > 2 else {"n": 0},
        "leave_worst_3": _sub(d_sorted[3:]) if n > 3 else {"n": 0},
        "leave_worst_5": _sub(d_sorted[5:]) if n > 5 else {"n": 0},
        "trim_2_2": _sub(d_sorted[2:-2]) if n > 4 else {"n": 0},
    }
    if orig_ret is not None:
        new_ret = orig_ret + deltas_pp / 100.0
        orig_nav = float(np.prod(1.0 + orig_ret))
        new_nav = float(np.prod(1.0 + new_ret))
        # Standalone NAV if worst K modified trades are restored to orig_ret
        nav_trim = {}
        for k_lbl, idxs_restore in [
            ("leave_worst_1_nav", order[:1]),
            ("leave_worst_2_nav", order[:2]),
            ("leave_worst_3_nav", order[:3]),
            ("leave_worst_5_nav", order[:5]),
            ("trim_2_2_nav", np.concatenate([order[:2], order[-2:]]) if n > 4 else np.array([], dtype=int)),
        ]:
            if len(idxs_restore) == 0 or len(idxs_restore) >= n:
                nav_trim[k_lbl] = None
            else:
                r_copy = new_ret.copy()
                r_copy[idxs_restore] = orig_ret[idxs_restore]
                nav_trim[k_lbl] = round(float(np.prod(1.0 + r_copy)), 4)
        out["standalone_nav"] = {"orig_nav": round(orig_nav, 4), "new_nav": round(new_nav, 4), **nav_trim}
    return out


def analyze_scenarios_dist() -> dict:
    s1_df = pd.read_parquet(f"{OUT_DIR}/rd052_scenario1_t0_events.parquet")
    s2_df = pd.read_parquet(f"{OUT_DIR}/rd052_scenario2_t1_auction.parquet")
    s3_df = pd.read_parquet(f"{OUT_DIR}/rd052_scenario3_intraday_5m.parquet")

    res = {"S1_T0_Dead": {}, "S2_T1_Auction": {}, "S3_Intraday_5m": {}}

    # S1: only actually modifiable trades (not already exiting at T+1 09:25 and sellable)
    for pfx in ("cbl1", "cal", "ind", "mkt"):
        m = (s1_df[f"{pfx}_cls_ld_d"] | s1_df[f"{pfx}_is_broken_damian_d"]) & (~s1_df["orig_already_tp1_925"]) & s1_df["can_sell_tp1_925"]
        sub = s1_df[m].copy()
        for bps in (0, 50):
            dlts = (sub[f"s1_ret_{bps}bps"] - sub["net_ret_030"]).to_numpy(float) * 100.0
            nms = [f"{r.buy_date} {r.name}({r.strategy})" for r in sub.itertuples(index=False)]
            res["S1_T0_Dead"][f"{pfx}_cls_or_damian_{bps}bps"] = dist_and_trim_stats(dlts, nms, sub["net_ret_030"].to_numpy(float))

    # S2: sellable at T+1 09:25
    for pfx in ("cbl1", "cal", "ind", "mkt"):
        for sname, msk in [
            (f"{pfx}_nuke_le5", s2_df[f"{pfx}_opn_pct_d"] <= -5.0),
            (f"{pfx}_nuke_le7", s2_df[f"{pfx}_opn_pct_d"] <= -7.0),
            (f"{pfx}_ld_open", s2_df[f"{pfx}_is_ld_opn_d"]),
        ]:
            sub = s2_df[msk & s2_df["can_sell_925"]].copy()
            for bps in (0, 50):
                dlts = (sub[f"s2_ret_{bps}bps"] - sub["net_ret_030"]).to_numpy(float) * 100.0
                nms = [f"{r.buy_date} {r.name}({r.strategy})" for r in sub.itertuples(index=False)]
                res["S2_T1_Auction"][f"{sname}_{bps}bps"] = dist_and_trim_stats(dlts, nms, sub["net_ret_030"].to_numpy(float))

    # S3: first actionable & sellable event per trade_uid
    for pfx in ("cbl1", "cal", "ind", "mkt"):
        sub_all = s3_df[(s3_df["leader_type"] == pfx) & (s3_df["status"].isin(["EXECUTABLE", "UNSELLABLE_LD_SEALED"]))]
        sub_first = sub_all.sort_values(["trade_uid", "hold_d", "t_ld"]).groupby("trade_uid", as_index=False).first()
        sub = sub_first[sub_first["sellable"]].copy()
        for bps in (0, 50):
            dlts = (sub[f"s3_mid_{bps}bps"] - sub["net_ret_orig"]).to_numpy(float) * 100.0
            nms = [f"{r.buy_date} {r.name}({r.strategy})" for r in sub.itertuples(index=False)]
            res["S3_Intraday_5m"][f"{pfx}_all_{bps}bps"] = dist_and_trim_stats(dlts, nms, sub["net_ret_orig"].to_numpy(float))
        # Also cbl1 weak (<0%) & zt_sealed
        if pfx == "cbl1":
            for slbl, smsk in [("zt_sealed", sub["is_zt_at_tld"]), ("weak_lt0", sub["ret_at_tld_vs_pc_pct"] < 0.0)]:
                ss = sub[smsk].copy()
                for bps in (0, 50):
                    dlts = (ss[f"s3_mid_{bps}bps"] - ss["net_ret_orig"]).to_numpy(float) * 100.0
                    nms = [f"{r.buy_date} {r.name}({r.strategy})" for r in ss.itertuples(index=False)]
                    res["S3_Intraday_5m"][f"cbl1_{slbl}_{bps}bps"] = dist_and_trim_stats(dlts, nms, ss["net_ret_orig"].to_numpy(float))

    return res


def analyze_7strat_and_v22_trim() -> dict:
    hold6 = pd.read_parquet(f"{OUT_DIR}/rd052_holding_days_pit.parquet")
    hold45 = pd.read_parquet(f"{OUT_DIR}/rd052_4to5_holding_days_pit.parquet")
    ev6 = pd.read_parquet(f"{OUT_DIR}/rd052_exit_scorecard_events.parquet")
    bars = s3.load_5m_dict()

    h45_sj = hold45[hold45["variant"] == "SJ114_7f_DtDefer_raw"].copy()
    ev45 = s3.compute_exit_scorecard_events(h45_sj, bars)
    ev7 = pd.concat([ev6[ev6["is_pass_official"] == 1], ev45], ignore_index=True)

    # All 1,195 official trades meta
    p6_tr = hold6[hold6["is_pass_official"] == 1][["trade_uid", "strategy", "buy_date", "exit_date", "c6", "name", "net_ret_030"]].drop_duplicates("trade_uid")
    p45_tr = h45_sj[["trade_uid", "strategy", "buy_date", "exit_date", "c6", "name", "net_ret_030"]].drop_duplicates("trade_uid")
    tr7_meta = pd.concat([p6_tr, p45_tr], ignore_index=True).set_index("trade_uid")

    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache_base = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_champ = v22.apply_v22_modifications(cache_base, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        raw45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]

    base_1s = v22.run_v22_sim(c_champ, v22.CFG_V21, raw_4to5_df=raw45, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
    base_2s = s4.run_v22_7strat_dual_slot(c_champ, raw45, pos_mode="Pos5")
    ref_1s, ref_2s = base_1s["dr_5y"], base_2s["dr_5y"]

    rule_specs = [
        ("SC_Full_60", 0.0), ("SC_Full_60", 50.0),
        ("SC_Full_70", 0.0), ("SC_Full_70", 50.0),
        ("SC_NoShield_60", 0.0), ("SC_NoShield_60", 50.0),
        ("CBL1_Nuke7_T1", 0.0), ("CBL1_Nuke7_T1", 50.0),
        ("WF_ForcedActive", 0.0), ("WF_ForcedActive", 50.0),
    ]

    standalone_7 = {}
    v22_trim_audit = {}

    for rname, bps in rule_specs:
        lbl = f"{rname}_{int(bps)}bps"
        emap = s3.resolve_rule_exit_for_trades(ev7, rname, extra_slip_bps=bps)

        # 1) Standalone 1,195 modified-trade distribution & leave-worst-K
        mod_rows = []
        for uid, (ned, neh, nnr) in emap.items():
            if uid in tr7_meta.index:
                mr = tr7_meta.loc[uid]
                if (ned < str(mr["exit_date"])) or (ned == str(mr["exit_date"]) and neh < 1500):
                    orig_r = float(mr["net_ret_030"])
                    mod_rows.append((uid, f"{mr['buy_date']} {mr['name']}({mr['strategy']})", orig_r, float(nnr), (float(nnr) - orig_r) * 100.0))
        if mod_rows:
            dlts = np.array([x[4] for x in mod_rows], dtype=float)
            nms = [x[1] for x in mod_rows]
            origs = np.array([x[2] for x in mod_rows], dtype=float)
            standalone_7[lbl] = dist_and_trim_stats(dlts, nms, origs)
        else:
            standalone_7[lbl] = {"n_mod": 0}

        # 2) Portfolio-level V22_Champion_7Strat (run full trim simulation for key 50bps & 0bps rules)
        if (rname, int(bps)) in [
            ("SC_Full_60", 50), ("SC_Full_60", 0),
            ("SC_Full_70", 0), ("SC_Full_70", 50),
            ("SC_NoShield_60", 0), ("SC_NoShield_60", 50),
            ("CBL1_Nuke7_T1", 50), ("WF_ForcedActive", 50),
        ]:
            # Map baseline-locked trades that are actually modified in 1-slot & 2-slot
            def _collect_locked_mods(tr_df: pd.DataFrame) -> list[tuple[str, str, float, float, float]]:
                mods = []
                for r in tr_df.itertuples(index=False):
                    if r.strategy == "4to5":
                        uid = f"4to5|SJ114_7f_DtDefer_raw|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}"
                    else:
                        uid = f"{r.strategy}|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}"
                    if uid in emap:
                        ned, neh, nnr = emap[uid]
                        ed, eh = str(r.exit_date)[:10], int(r.exit_hhmm)
                        if (ned < ed) or (ned == ed and neh < eh):
                            mods.append((uid, f"{str(r.buy_date)[:10]} {getattr(r, 'name', r.code)}({r.strategy})", float(r.net_ret), float(nnr), (float(nnr) - float(r.net_ret)) * 100.0))
                return mods

            mods_1s = _collect_locked_mods(base_1s["trades_df"])
            mods_2s = _collect_locked_mods(base_2s["trades_df"])

            def _sim_with_exempt(mods_list: list, exempt_mode: str, is_2s: bool) -> dict:
                if not mods_list:
                    return {}
                mods_sorted = sorted(mods_list, key=lambda x: x[4])  # worst first
                if exempt_mode == "full":
                    drop_uids = set()
                elif exempt_mode == "leave_worst_1":
                    drop_uids = {mods_sorted[0][0]}
                elif exempt_mode == "leave_worst_2":
                    drop_uids = {x[0] for x in mods_sorted[:2]}
                elif exempt_mode == "leave_worst_3":
                    drop_uids = {x[0] for x in mods_sorted[:3]}
                elif exempt_mode == "leave_worst_5":
                    drop_uids = {x[0] for x in mods_sorted[:5]}
                elif exempt_mode == "trim_2_2":
                    if len(mods_sorted) <= 4:
                        return {"skipped": True}
                    drop_uids = {x[0] for x in (mods_sorted[:2] + mods_sorted[-2:])}
                else:
                    raise ValueError(exempt_mode)

                em_sub = {k: v for k, v in emap.items() if k not in drop_uids}
                em_6 = {k: v for k, v in em_sub.items() if not k.startswith("4to5|")}
                em_45 = {f"{k.split('|')[2]}|{k.split('|')[3]}": v for k, v in em_sub.items() if k.startswith("4to5|")}
                c_m = s3.patch_cache_with_exits(c_champ, em_6) if em_6 else c_champ
                r45_m = s4.patch_raw_4to5_with_exits(raw45, em_45) if em_45 else raw45

                if not is_2s:
                    # Table A locked + Table B dynamic 1-slot
                    sim_a = s3.run_locked_buy_sim(base_1s["trades_df"], {**em_6, **{f"4to5|{k}": v for k, v in em_45.items()}}, c_champ)
                    ma = s3.compute_d15_metrics(sim_a, c_champ, ref_dr_5y=ref_1s)
                    sim_b = v22.run_v22_sim(c_m, v22.CFG_V21, raw_4to5_df=r45_m, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
                    mb = s3.compute_d15_metrics(sim_b, c_champ, ref_dr_5y=ref_1s)
                    return {
                        "A_5y_nav": ma["FULL_5Y"]["nav"], "A_oos_nav": ma["OOS_2526"]["nav"], "A_p": ma["vs_base_5y"]["paired_p"],
                        "B_5y_nav": mb["FULL_5Y"]["nav"], "B_is_nav": mb["IS_le24"]["nav"], "B_oos_nav": mb["OOS_2526"]["nav"],
                        "B_sharpe": mb["FULL_5Y"]["sharpe"], "B_t": mb["vs_base_5y"]["paired_t"], "B_p": mb["vs_base_5y"]["paired_p"],
                    }
                else:
                    sim_b2 = s4.run_v22_7strat_dual_slot(c_m, r45_m, pos_mode="Pos5")
                    mb2 = s3.compute_d15_metrics(sim_b2, c_champ, ref_dr_5y=ref_2s, slot_weight=0.5)
                    return {
                        "B2_5y_nav": mb2["FULL_5Y"]["nav"], "B2_is_nav": mb2["IS_le24"]["nav"], "B2_oos_nav": mb2["OOS_2526"]["nav"],
                        "B2_y26_nav": mb2["Y2026"]["nav"], "B2_sharpe": mb2["FULL_5Y"]["sharpe"],
                        "B2_t": mb2["vs_base_5y"]["paired_t"], "B2_p": mb2["vs_base_5y"]["paired_p"],
                    }

            modes = ["full", "leave_worst_1", "leave_worst_2", "leave_worst_3", "leave_worst_5", "trim_2_2"]
            v22_trim_audit[lbl] = {
                "1s_locked_mod_dist": dist_and_trim_stats(
                    np.array([x[4] for x in mods_1s], dtype=float),
                    [x[1] for x in mods_1s],
                    np.array([x[2] for x in mods_1s], dtype=float),
                ) if mods_1s else {"n_mod": 0},
                "2s_locked_mod_dist": dist_and_trim_stats(
                    np.array([x[4] for x in mods_2s], dtype=float),
                    [x[1] for x in mods_2s],
                    np.array([x[2] for x in mods_2s], dtype=float),
                ) if mods_2s else {"n_mod": 0},
                "1s_portfolio_trim": {m: _sim_with_exempt(mods_1s, m, is_2s=False) for m in modes},
                "2s_portfolio_trim": {m: _sim_with_exempt(mods_2s, m, is_2s=True) for m in modes},
            }

    return {
        "v22_baseline": {
            "1s_5y_nav": round(float(np.prod(1.0 + ref_1s)), 4),
            "1s_oos_nav": round(float(np.prod(1.0 + ref_1s[[i for i, d in enumerate(c_champ['cal_5y']) if d >= '2025-01-01']])), 4),
            "2s_5y_nav": round(float(np.prod(1.0 + ref_2s)), 4),
            "2s_oos_nav": round(float(np.prod(1.0 + ref_2s[[i for i, d in enumerate(c_champ['cal_5y']) if d >= '2025-01-01']])), 4),
        },
        "standalone_7strat_1195": standalone_7,
        "v22_7strat_trim_sims": v22_trim_audit,
    }


def main():
    t0 = time.time()
    print("[Addendum] Computing trade-level modification distributions & leave-worst-K / two-sided trims ...", flush=True)
    scen_dist = analyze_scenarios_dist()
    port_dist = analyze_7strat_and_v22_trim()

    # Load existing redteam audit and embed Check 5 cleanly
    aud_path = f"{OUT_DIR}/rd052_redteam_audit.json"
    aud = json.load(open(aud_path, encoding="utf-8"))
    aud["check5_mod_dist_and_leave_worst_trim"] = s3.sanitize_json({
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "scenarios_mod_dist": scen_dist,
        **port_dist,
    })
    with open(aud_path, "w", encoding="utf-8") as f:
        json.dump(aud, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE Addendum in {time.time()-t0:.1f}s]")
    print("\n=== 1. SCENARIOS (50bps) BETTER% / MEDIAN / LEAVE-WORST-K ===")
    for grp, dct in scen_dist.items():
        for k, v in dct.items():
            if k.endswith("_50bps") and v.get("n_mod", 0) > 0:
                print(f"  {grp} | {k}: n={v['n_mod']} | better={v['better_pct']}% worse={v['worse_pct']}% | mean={v['mean_delta_pp']:+.2f} med={v['median_delta_pp']:+.2f} | lw2={v['leave_worst_2'].get('mean_pp')} lw5={v['leave_worst_5'].get('mean_pp')} trim22={v['trim_2_2'].get('mean_pp')}")

    print("\n=== 2. STANDALONE 7-STRAT (1,195 TRADES) MOD DIST ===")
    for k, v in port_dist["standalone_7strat_1195"].items():
        if v.get("n_mod", 0) > 0:
            print(f"  {k}: n={v['n_mod']} | better={v['better_pct']}% worse={v['worse_pct']}% | mean={v['mean_delta_pp']:+.2f} med={v['median_delta_pp']:+.2f} | lw1={v['leave_worst_1'].get('mean_pp')} lw2={v['leave_worst_2'].get('mean_pp')} lw3={v['leave_worst_3'].get('mean_pp')} lw5={v['leave_worst_5'].get('mean_pp')} trim22={v['trim_2_2'].get('mean_pp')} | worst1={v['worst1_name']}({v['min_delta_pp']})")

    print("\n=== 3. V22_CHAMPION_7STRAT BASELINE vs LEAVE-WORST-K TRIMMED PORTFOLIOS ===")
    print("Baseline:", port_dist["v22_baseline"])
    for lbl, obj in port_dist["v22_7strat_trim_sims"].items():
        print(f"\n--- {lbl} ---")
        d1 = obj["1s_locked_mod_dist"]
        d2 = obj["2s_locked_mod_dist"]
        print(f"  1S locked mods: n={d1.get('n_mod')} better={d1.get('better_pct')}% worse={d1.get('worse_pct')}% mean={d1.get('mean_delta_pp')} med={d1.get('median_delta_pp')} | lw1={d1.get('leave_worst_1',{}).get('mean_pp')} lw2={d1.get('leave_worst_2',{}).get('mean_pp')} lw5={d1.get('leave_worst_5',{}).get('mean_pp')} trim22={d1.get('trim_2_2',{}).get('mean_pp')}")
        for m, res_m in obj["1s_portfolio_trim"].items():
            if res_m and not res_m.get("skipped"):
                print(f"    1S [{m}]: A_5Y={res_m['A_5y_nav']:,.0f} B_5Y={res_m['B_5y_nav']:,.0f} B_OOS={res_m['B_oos_nav']:,.1f} Sh={res_m['B_sharpe']} p={res_m['B_p']}")
        print(f"  2S locked mods: n={d2.get('n_mod')} better={d2.get('better_pct')}% worse={d2.get('worse_pct')}% mean={d2.get('mean_delta_pp')} med={d2.get('median_delta_pp')} | lw1={d2.get('leave_worst_1',{}).get('mean_pp')} lw2={d2.get('leave_worst_2',{}).get('mean_pp')} lw5={d2.get('leave_worst_5',{}).get('mean_pp')} trim22={d2.get('trim_2_2',{}).get('mean_pp')}")
        for m, res_m in obj["2s_portfolio_trim"].items():
            if res_m and not res_m.get("skipped"):
                print(f"    2S [{m}]: B2_5Y={res_m['B2_5y_nav']:,.0f} B2_IS={res_m['B2_is_nav']:,.1f} B2_OOS={res_m['B2_oos_nav']:,.1f} B2_Y26={res_m['B2_y26_nav']:.2f} Sh={res_m['B2_sharpe']} p={res_m['B2_p']}")


if __name__ == "__main__":
    main()
