#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Deep Red-Team Investigation on `S3 cbl1 5m` (Full n=64 & ZT-Sealed n=13):
  1. Complete 13-trade forensics of `S3 cbl1 5m · is_zt_at_tld==1` (including bar-by-bar 5m liquidity at t_ld and t_sell,
     orig_exit_reason, IS vs OOS split, deduplicated by stock-event, leave-worst-K & trim(2,2)).
  2. Complete IS vs OOS split & leave-worst-K / trim(2,2) for `S3 cbl1 5m` full n=64 (and non-ZT n=51).
  3. Full Portfolio Integration across V20, V21, V22_Champion_7Strat (1-Slot & 2-Slot; Table A & Table B;
     0bps & 50bps; Full vs Leave-Worst-1 / Leave-Worst-2 / Trim(2,2)) for:
       - `S3_CBL1_ZT` (only is_zt_at_tld)
       - `S3_CBL1_All` (all cbl1 5m)
  4. Also check `buyable_3927` broader sample for `S3 cbl1 5m` ZT-sealed!
Zero yfinance (D12). Zero edits to production V20/V21/V22 scripts.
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

import _rd038_engine as eng
import _rd049_common as cm49
import _v22_engine as v22
import step2_fetch_5m_and_scenarios as s2
import step3_exit_scorecard_and_portfolio_sim as s3
import step4_4to5_and_v22_full7_audit as s4


def trim_stats(deltas_pp: np.ndarray) -> dict:
    n = len(deltas_pp)
    if n == 0:
        return {"n": 0}
    ds = np.sort(deltas_pp)
    t0, p0 = stats.ttest_1samp(deltas_pp, 0.0) if n >= 2 else (0.0, 1.0)
    def _m(arr):
        return None if len(arr) == 0 else round(float(arr.mean()), 2)
    return {
        "n": int(n),
        "better_cnt": int((deltas_pp > 1e-6).sum()),
        "worse_cnt": int((deltas_pp < -1e-6).sum()),
        "better_pct": round(float((deltas_pp > 1e-6).mean() * 100.0), 1),
        "worse_pct": round(float((deltas_pp < -1e-6).mean() * 100.0), 1),
        "mean_pp": round(float(deltas_pp.mean()), 2),
        "med_pp": round(float(np.median(deltas_pp)), 2),
        "min_pp": round(float(ds[0]), 2),
        "max_pp": round(float(ds[-1]), 2),
        "t": round(float(t0), 3),
        "p": round(float(p0), 4),
        "lw1_mean": _m(ds[1:]) if n > 1 else None,
        "lw2_mean": _m(ds[2:]) if n > 2 else None,
        "lw3_mean": _m(ds[3:]) if n > 3 else None,
        "lw5_mean": _m(ds[5:]) if n > 5 else None,
        "trim22_mean": _m(ds[2:-2]) if n > 4 else None,
    }


def main():
    t0 = time.time()
    hold6 = pd.read_parquet(f"{OUT_DIR}/rd052_holding_days_pit.parquet")
    hold45 = pd.read_parquet(f"{OUT_DIR}/rd052_4to5_holding_days_pit.parquet")
    s3_df = pd.read_parquet(f"{OUT_DIR}/rd052_scenario3_intraday_5m.parquet")
    ev6 = pd.read_parquet(f"{OUT_DIR}/rd052_exit_scorecard_events.parquet")
    bars = s3.load_5m_dict()

    # 1. Extract exact S3 cbl1 first actionable events (and sellable subset n=64 vs all n=69)
    cbl1_act = s3_df[(s3_df["leader_type"] == "cbl1") & (s3_df["status"].isin(["EXECUTABLE", "UNSELLABLE_LD_SEALED"]))].sort_values(["trade_uid", "hold_d", "t_ld"]).groupby("trade_uid", as_index=False).first()
    cbl1_exec = cbl1_act[cbl1_act["sellable"]].copy()
    print(f"S3 cbl1 all_first={len(cbl1_act)}, sellable_exec={len(cbl1_exec)}, unsellable={len(cbl1_act)-len(cbl1_exec)}")

    # 1a. Full 13 ZT_SEALED cases with bar-by-bar microstructure at t_ld and t_sell
    zt13 = cbl1_exec[cbl1_exec["is_zt_at_tld"]].copy()
    zt13["delta_0_pp"] = (zt13["s3_mid_0bps"] - zt13["net_ret_orig"]) * 100.0
    zt13["delta_50_pp"] = (zt13["s3_mid_50bps"] - zt13["net_ret_orig"]) * 100.0

    zt13_details = []
    for r in zt13.sort_values("buy_date").itertuples(index=False):
        mb = bars[(r.c6, r.hold_d)]
        m_hh = mb[:, 0].astype(int)
        i_ld = int(np.searchsorted(m_hh, int(r.t_ld)))
        i_sl = int(np.searchsorted(m_hh, int(r.t_sell)))
        b_ld = mb[i_ld]
        b_sl = mb[i_sl]
        my_zt = float(r.my_zt_px)
        still_zt_next_open = bool(b_sl[1] >= my_zt - 0.005)
        still_zt_next_close = bool(b_sl[4] >= my_zt - 0.005)
        zt13_details.append({
            "win": "IS" if r.buy_date <= "2024-12-31" else "OOS",
            "strategy": r.strategy, "buy_date": r.buy_date, "exit_date": r.exit_date,
            "c6": r.c6, "name": r.name, "hold_d": r.hold_d, "hold_off": int(r.hold_offset),
            "leader": f"{r.leader_c6}({r.leader_name})", "t_ld": int(r.t_ld), "t_sell": int(r.t_sell),
            "zt_px": round(my_zt, 2),
            "bar_sell_ohloc": f"{b_sl[1]:.2f}/{b_sl[2]:.2f}/{b_sl[3]:.2f}/{b_sl[4]:.2f}",
            "zt_at_sell_open": still_zt_next_open, "zt_at_sell_close": still_zt_next_close,
            "px_mid": round(float(r.px_next_mid), 2),
            "orig_exit_reason": r.exit_reason,
            "orig_ret_pct": round(float(r.net_ret_orig) * 100.0, 2),
            "new_0bps_pct": round(float(r.s3_mid_0bps) * 100.0, 2),
            "delta_0_pp": round(float(r.delta_0_pp), 2),
            "delta_50_pp": round(float(r.delta_50_pp), 2),
        })
    print("\n=== ALL 13 ZT_SEALED CASES (CHRONOLOGICAL) ===")
    print(pd.DataFrame(zt13_details).to_string(index=False))

    # 1b. IS vs OOS breakdown for zt13 (n=13), non-ZT (n=51), and cbl1_exec (n=64)
    cbl1_exec["delta_0_pp"] = (cbl1_exec["s3_mid_0bps"] - cbl1_exec["net_ret_orig"]) * 100.0
    cbl1_exec["delta_50_pp"] = (cbl1_exec["s3_mid_50bps"] - cbl1_exec["net_ret_orig"]) * 100.0
    nonzt = cbl1_exec[~cbl1_exec["is_zt_at_tld"]].copy()

    splits = {}
    for gname, gdf in [("cbl1_exec_64", cbl1_exec), ("cbl1_zt_13", zt13), ("cbl1_nonzt_51", nonzt)]:
        splits[gname] = {}
        for wlbl, msk in [
            ("ALL", pd.Series(True, index=gdf.index)),
            ("IS_le24", gdf["buy_date"] <= "2024-12-31"),
            ("OOS_2526", gdf["buy_date"] >= "2025-01-01"),
            ("OOS_Y26", gdf["buy_date"] >= "2026-01-01"),
        ]:
            sub = gdf[msk]
            splits[gname][wlbl] = {
                "0bps": trim_stats(sub["delta_0_pp"].to_numpy(float)),
                "50bps": trim_stats(sub["delta_50_pp"].to_numpy(float)),
            }
    print("\n=== IS vs OOS BREAKDOWN (S3 CBL1: ALL 64 vs ZT 13 vs NON-ZT 51) ===")
    for gname, wdict in splits.items():
        print(f"\n--- {gname} ---")
        for wlbl, bps_d in wdict.items():
            for b_k, st in bps_d.items():
                print(f"  {wlbl:8s} {b_k:5s}: {st}")

    # 2. Check full buyable_3927 pool for S3 cbl1 ZT_SEALED (extra OOS/sample check!)
    # Check if we already have 5m bars for some buyable trades, or how many additional cbl1_hit_ld_d exist in buyable_3927
    buy_cand = hold6[(hold6["is_pass_official"] == 0) & (hold6["hold_offset"] >= 1) & ~((hold6["is_exit_day"]) & (hold6["exit_hhmm"] == 925))].copy()
    buy_cbl1 = buy_cand[buy_cand["cbl1_hit_ld_d"] & (~buy_cand["cbl1_is_ld_opn_d"])]
    buy_cbl1_zt_daily = buy_cbl1[buy_cbl1["my_is_zt"]]
    print(f"\nNon-official buyable pool additional S3 cbl1 hits: {len(buy_cbl1)} rows ({buy_cbl1['trade_uid'].nunique()} trades), of which daily my_is_zt={len(buy_cbl1_zt_daily)}")
    # Check how many of buy_cbl1 already have 5m bars in cache
    have_bars = sum(1 for r in buy_cbl1.itertuples(index=False) if (r.c6, r.hold_d) in bars and (r.cbl1_c6, r.hold_d) in bars)
    print(f"  Already cached in 5m bars: {have_bars}/{len(buy_cbl1)}")

    # 3. Portfolio Integration across V20, V21, V22_Champion_7Strat (1-Slot & 2-Slot; 0bps & 50bps; Full vs Leave-Worst-1 / Leave-Worst-2 / Trim(2,2))
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache_base = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_champ = v22.apply_v22_modifications(cache_base, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        raw45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]

    ev45 = s3.compute_exit_scorecard_events(hold45[hold45["variant"] == "SJ114_7f_DtDefer_raw"].copy(), bars)
    ev7 = pd.concat([ev6, ev45], ignore_index=True)

    def _build_cbl1_5m_map(zt_only: bool, bps: float) -> dict[str, tuple[str, int, float]]:
        slip = bps / 10000.0
        sub = ev7[ev7["cbl1_intra_hit"] & ev7["sellable_5m"]].copy()
        if zt_only:
            sub = sub[sub["my_zt_at_tld"]]
        out = {}
        for uid, grp in sub.sort_values(["trade_uid", "hold_d"]).groupby("trade_uid", sort=False):
            r = grp.iloc[0]
            out[uid] = (str(r["hold_d"]), int(r["t_sell"]), float((1.0 + float(r["ret_5m_030"])) * (1.0 - slip) - 1.0))
        return out

    systems_all = [
        ("V20_1S", cache_base, cm49.CFG_V20, False, False),
        ("V21_1S", cache_base, cm49.CFG_V21, False, False),
        ("V22_7S_1S", c_champ, v22.CFG_V21, True, False),
        ("V22_7S_2S", c_champ, v22.CFG_V21, True, True),
    ]

    port_out = []
    for sys_lbl, base_c, cfg, is_7s, is_2s in systems_all:
        if is_7s and not is_2s:
            base_sim = v22.run_v22_sim(base_c, cfg, raw_4to5_df=raw45, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
        elif is_7s and is_2s:
            base_sim = s4.run_v22_7strat_dual_slot(base_c, raw45, pos_mode="Pos5")
        else:
            base_sim = eng.run_bundle_sim(base_c, cfg, fee_mode="030")
        ref_dr = base_sim["dr_5y"]
        bm = s3.compute_d15_metrics(base_sim, base_c, ref_dr_5y=ref_dr, slot_weight=(0.5 if is_2s else 1.0))
        oos_pos = [i for i, d in enumerate(base_c["cal_5y"]) if d >= "2025-01-01"]
        is_pos = [i for i, d in enumerate(base_c["cal_5y"]) if d <= "2024-12-31"]

        for rule_lbl, zt_only in [("S3_CBL1_ZT", True), ("S3_CBL1_All64", False)]:
            for bps in (0.0, 50.0):
                emap = _build_cbl1_5m_map(zt_only, bps)
                # Find baseline-locked modified trades in this portfolio
                mods = []
                for r in base_sim["trades_df"].itertuples(index=False):
                    uid = f"4to5|SJ114_7f_DtDefer_raw|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}" if r.strategy == "4to5" else f"{r.strategy}|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}"
                    if uid in emap:
                        ned, neh, nnr = emap[uid]
                        if (ned < str(r.exit_date)[:10]) or (ned == str(r.exit_date)[:10] and neh < int(r.exit_hhmm)):
                            mods.append((uid, f"{str(r.buy_date)[:10]} {getattr(r,'name',r.code)}", float(r.net_ret), float(nnr), (float(nnr) - float(r.net_ret)) * 100.0))
                mods_sorted = sorted(mods, key=lambda x: x[4])
                d_arr = np.array([x[4] for x in mods_sorted], dtype=float)

                for trim_lbl, drop_n in [("full", 0), ("leave_worst_1", 1), ("leave_worst_2", 2), ("trim_2_2", -2)]:
                    if drop_n > 0 and len(mods_sorted) <= drop_n:
                        continue
                    if drop_n == -2 and len(mods_sorted) <= 4:
                        continue
                    if drop_n == 0:
                        drop_uids = set()
                    elif drop_n > 0:
                        drop_uids = {x[0] for x in mods_sorted[:drop_n]}
                    else:
                        drop_uids = {x[0] for x in (mods_sorted[:2] + mods_sorted[-2:])}

                    em_sub = {k: v for k, v in emap.items() if k not in drop_uids}
                    em_6 = {k: v for k, v in em_sub.items() if not k.startswith("4to5|")}
                    em_45 = {f"{k.split('|')[2]}|{k.split('|')[3]}": v for k, v in em_sub.items() if k.startswith("4to5|")}
                    c_m = s3.patch_cache_with_exits(base_c, em_6) if em_6 else base_c
                    r45_m = s4.patch_raw_4to5_with_exits(raw45, em_45) if (is_7s and em_45) else raw45

                    # Table A locked-buy (for 1S systems)
                    if not is_2s:
                        sim_a = s3.run_locked_buy_sim(base_sim["trades_df"], {**em_6, **{f"4to5|{k}": v for k, v in em_45.items()}}, base_c)
                        ma = s3.compute_d15_metrics(sim_a, base_c, ref_dr_5y=ref_dr)
                        a_5y, a_is, a_oos, a_p = ma["FULL_5Y"]["nav"], ma["IS_le24"]["nav"], ma["OOS_2526"]["nav"], ma["vs_base_5y"]["paired_p"]
                    else:
                        a_5y = a_is = a_oos = a_p = None

                    if is_7s and not is_2s:
                        sim_b = v22.run_v22_sim(c_m, cfg, raw_4to5_df=r45_m, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
                    elif is_7s and is_2s:
                        sim_b = s4.run_v22_7strat_dual_slot(c_m, r45_m, pos_mode="Pos5")
                    else:
                        sim_b = eng.run_bundle_sim(c_m, cfg, fee_mode="030")
                    mb = s3.compute_d15_metrics(sim_b, base_c, ref_dr_5y=ref_dr, slot_weight=(0.5 if is_2s else 1.0))

                    dd_is = sim_b["dr_5y"][is_pos] - ref_dr[is_pos]
                    sd_is = float(np.std(dd_is, ddof=1))
                    t_is = float(np.mean(dd_is) / (sd_is / math.sqrt(len(dd_is)))) if sd_is > 1e-12 else 0.0
                    p_is = float(2.0 * stats.t.sf(abs(t_is), df=len(dd_is) - 1)) if sd_is > 1e-12 else 1.0

                    dd_oos = sim_b["dr_5y"][oos_pos] - ref_dr[oos_pos]
                    sd_oos = float(np.std(dd_oos, ddof=1))
                    t_oos = float(np.mean(dd_oos) / (sd_oos / math.sqrt(len(dd_oos)))) if sd_oos > 1e-12 else 0.0
                    p_oos = float(2.0 * stats.t.sf(abs(t_oos), df=len(dd_oos) - 1)) if sd_oos > 1e-12 else 1.0

                    port_out.append({
                        "sys": sys_lbl, "rule": rule_lbl, "bps": int(bps), "trim": trim_lbl,
                        "n_mod_locked": len(mods_sorted),
                        "better_pct": round(float((d_arr > 1e-6).mean() * 100.0), 1) if len(d_arr) else 0.0,
                        "med_pp": round(float(np.median(d_arr)), 2) if len(d_arr) else 0.0,
                        "base_5y": bm["FULL_5Y"]["nav"], "base_is": bm["IS_le24"]["nav"], "base_oos": bm["OOS_2526"]["nav"],
                        "A_5y": a_5y, "A_is": a_is, "A_oos": a_oos, "A_p5y": a_p,
                        "B_5y": mb["FULL_5Y"]["nav"], "B_is": mb["IS_le24"]["nav"], "B_oos": mb["OOS_2526"]["nav"],
                        "B_y26": mb["Y2026"]["nav"], "B_mdd": mb["FULL_5Y"]["mdd_pct"], "B_sh": mb["FULL_5Y"]["sharpe"],
                        "B_t5y": mb["vs_base_5y"]["paired_t"], "B_p5y": mb["vs_base_5y"]["paired_p"],
                        "B_t_is": round(t_is, 3), "B_p_is": round(p_is, 4),
                        "B_t_oos": round(t_oos, 3), "B_p_oos": round(p_oos, 4),
                        "mods_list": [(x[1], round(x[2]*100, 2), round(x[3]*100, 2), round(x[4], 2)) for x in mods_sorted] if trim_lbl == "full" and bps == 0 else None,
                    })

    df_p = pd.DataFrame(port_out)
    print("\n=== PORTFOLIO RESULTS (V20 / V21 / V22_7S_1S / V22_7S_2S) ===")
    cols_show = ["sys", "rule", "bps", "trim", "n_mod_locked", "better_pct", "med_pp", "base_5y", "A_5y", "B_5y", "base_is", "B_is", "base_oos", "B_oos", "B_p5y", "B_p_is", "B_p_oos"]
    print(df_p[cols_show].to_string(index=False))

    print("\n=== EXACT LOCKED MODS IN EACH SYSTEM (0bps) ===")
    for r in port_out:
        if r["mods_list"] is not None:
            print(f"{r['sys']} | {r['rule']}: {r['mods_list']}")

    out_json = {
        "zt13_details": zt13_details,
        "splits": splits,
        "portfolio_results": [ {k: v for k, v in r.items() if k != "mods_list"} for r in port_out ],
        "locked_mods_0bps": {f"{r['sys']}|{r['rule']}": r["mods_list"] for r in port_out if r["mods_list"] is not None},
    }
    with open(f"{OUT_DIR}/rd052_cbl1_5m_deep_audit.json", "w", encoding="utf-8") as f:
        json.dump(s3.sanitize_json(out_json), f, ensure_ascii=False, indent=2)
    print(f"\n[DONE deep audit in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
