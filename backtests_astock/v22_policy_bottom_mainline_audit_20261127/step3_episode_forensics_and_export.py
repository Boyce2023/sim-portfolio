#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_episode_forensics_and_export.py — Historical Episode Forensics (True Bottoms vs False Bottom Traps),
Exact Cut/Added Stock Lists per Episode, Dual-Scissors Outlier Audit on All Top Variants,
and Consolidated JSON/CSV Export.
Zero yfinance (D12). Read-only on upstream files.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import _pit_common as pc  # noqa: E402
import _p5_engine as p5  # noqa: E402
import _v22_engine as v22  # noqa: E402
import step2_run_policy_bottom_experiments as s2  # noqa: E402


EPISODES = [
    ("TRUE_2022_0427", "TRUE_BOTTOM", "2022-04-27", "2022-06-21"),
    ("TRUE_2024_0206", "TRUE_BOTTOM", "2024-01-22", "2024-03-15"),
    ("TRUE_2024_0924", "TRUE_BOTTOM", "2024-09-23", "2024-11-15"),
    ("TRUE_2025_0408", "TRUE_BOTTOM", "2025-04-08", "2025-05-30"),
    ("TRUE_2026_ALL", "TRUE_BOTTOM_2026", "2026-01-01", "2026-11-16"),
    ("TRUE_2026_0409", "TRUE_BOTTOM_2026_SUB", "2026-04-08", "2026-05-15"),
    ("TRUE_2026_0720", "TRUE_BOTTOM_2026_SUB", "2026-07-20", "2026-08-31"),
    ("TRUE_2026_1012", "TRUE_BOTTOM_2026_SUB", "2026-10-12", "2026-11-16"),
    ("TRAP_2022_0316", "FALSE_TRAP", "2022-03-10", "2022-04-18"),
    ("TRAP_2023_0724", "FALSE_TRAP", "2023-07-10", "2023-08-23"),
    ("TRAP_2023_0827", "FALSE_TRAP", "2023-08-24", "2023-10-10"),
]


def calc_ep_stats(tr_df: pd.DataFrame, c300_ret_ep: float, c1000_ret_ep: float, s: str, e: str) -> dict:
    sub = tr_df[tr_df["buy_date"].between(s, e)] if (tr_df is not None and not tr_df.empty) else pd.DataFrame()
    if sub.empty:
        return {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "nav_ret_pct": 0.0, "ex_csi300_pp": round(-c300_ret_ep, 2), "ex_csi1000_pp": round(-c1000_ret_ep, 2)}
    r = sub["net_ret"].to_numpy(float)
    nav_ret = (float(np.prod(1.0 + r)) - 1.0) * 100.0
    return {
        "n": int(len(r)),
        "wr_pct": round(float((r > 0).mean() * 100.0), 1),
        "mean_pct": round(float(r.mean() * 100.0), 2),
        "nav_ret_pct": round(nav_ret, 2),
        "ex_csi300_pp": round(nav_ret - c300_ret_ep, 2),
        "ex_csi1000_pp": round(nav_ret - c1000_ret_ep, 2),
    }


def main():
    t0 = time.time()
    with open(f"{pc.CACHE_DIR}/pit_universe_full.pkl", "rb") as f:
        u = pickle.load(f)
    with open(f"{pc.CACHE_DIR}/selected_ledgers.pkl", "rb") as f:
        sl = pickle.load(f)

    cal_5y = u["cal_5y"]
    win_df = u["win_df"]
    win_lu = win_df.set_index("date")
    master_581 = u["master_581"].copy()
    for wcol in ["win_a_s1", "win_a_s1_75", "win_b_h60", "win_b_dyn", "win_c_20d", "win_c_60d"]:
        master_581[wcol] = master_581["buy_date"].map(win_lu[wcol].to_dict()).fillna(False)

    raw_p5 = p5.load_p5_raw_assets()
    c_p2 = raw_p5["c_p2"]
    pools_ext_tags = {}
    for st, dft in u["pools_ext_tags"].items():
        d2 = dft.copy()
        for wcol in ["win_a_s1", "win_a_s1_75", "win_b_h60", "win_b_dyn", "win_c_20d", "win_c_60d"]:
            d2[wcol] = d2["buy_date"].map(win_lu[wcol].to_dict()).fillna(False)
        pools_ext_tags[st] = d2
    df45 = u["pass_parts"]["4to5"].copy()
    ut = u["ut_full_raw"].copy()
    for wcol in ["win_a_s1", "win_a_s1_75", "win_b_h60", "win_b_dyn", "win_c_20d", "win_c_60d"]:
        df45[wcol] = df45["buy_date"].map(win_lu[wcol].to_dict()).fillna(False)
        ut[wcol] = ut["buy_date"].map(win_lu[wcol].to_dict()).fillna(False)

    # Tag lookup for master_581 + pass_parts for printing human-readable tags in diffs
    tag_lu = {}
    for df_src in [master_581] + list(pools_ext_tags.values()) + [df45]:
        for r in df_src.itertuples(index=False):
            tag_lu[(str(r.buy_date)[:10], str(r.code).zfill(6), str(r.strategy))] = {
                "pfam": getattr(r, "primary_fam", ""),
                "hfam": getattr(r, "hyped_fam", ""),
                "p3": getattr(r, "p3_sector", ""),
                "kpl5": bool(getattr(r, "m1_kpl_top5", False)),
                "m2tg": bool(getattr(r, "m2_tech_growth", False)),
                "tags": str(getattr(r, "t1_kpl_tags", ""))[:60],
            }

    base_tr = sl["BASE"]

    # Build representative rule ledgers (including Swap NoSh & ArchB)
    rep_rules = {
        "BASE_V22": base_tr,
        "ArchA|A_S1|M1_KPL_Top5": sl["ArchA|A_S1|M1_KPL_Top5"],
        "ArchA|A_S1|M2_TechGrowth": sl["ArchA|A_S1|M2_TechGrowth"],
        "ArchA|A_S1|M4_Ban_2to3": sl["ArchA|A_S1|M4_Ban_2to3"],
        "ArchA|A_S1|M4_Ban_NonM2_2to3": sl["ArchA|A_S1|M4_Ban_NonM2_2to3"],
        "ArchB|A_S1|M2_TechGrowth": sl["ArchB|A_S1|M2_TechGrowth"],
        "ArchB|A_S1|M4_Ban_NonM2_2to3": sl["ArchB|A_S1|M4_Ban_NonM2_2to3"],
        "ArchA|B_H60|M1_KPL_Top5": sl["ArchA|B_H60|M1_KPL_Top5"],
        "ArchA|B_H60|M2_TechGrowth": sl["ArchA|B_H60|M2_TechGrowth"],
        "ArchA|B_H60|M4_Ban_2to3": sl["ArchA|B_H60|M4_Ban_2to3"],
        "ArchA|C_20d|M4_Ban_2to3": sl["ArchA|C_20d|M4_Ban_2to3"],
        "ArchA|C_20d|M2_TechGrowth": sl["ArchA|C_20d|M2_TechGrowth"],
        "ArchA|C_60d|M2_TechGrowth": sl["ArchA|C_60d|M2_TechGrowth"],
    }

    # Add ArchB|A_S1_75|M2_TechGrowth and Holding Swaps
    mb_s1_75 = s2.build_arch_b_master(c_p2, pools_ext_tags, df45, ut, keep_fn=lambda d: (~d["win_a_s1_75"].to_numpy(bool)) | d["m2_tech_growth"].to_numpy(bool))
    rep_rules["ArchB|A_S1_75|M2_TechGrowth"] = p5.run_priority_sim(mb_s1_75, p5.make_engine_s2c_rank_fn({"4to5_S120": 900, "4to5_114_119": 900}), cal_5y, allow_untrig=True)["trades_df"]
    rep_rules["Swap|A_S1|Is_2to3|ZTSh"] = sl["Swap|A_S1|Is_2to3|CondMainline_Same0925_ZTSh"]["trades_df"]
    rep_rules["Swap|A_S1|Is_2to3|NoSh"] = s2.run_holding_swap_sim(
        master_581, cal_5y, u["hold_bar_lu"], win_df["win_a_s1"].to_numpy(bool),
        lambda h: str(h["strategy"]) == "2to3", None, "cond_mainline", "m2_tech_growth", True, False
    )["trades_df"]

    # 1. Episode Forensics & Exact Cut/Added Diffs
    ep_rows = []
    diff_rows = []
    for ep_id, ep_type, s_dt, e_dt in EPISODES:
        m_w = win_df["date"].between(s_dt, e_dt)
        c300_ret = (float(np.prod(1.0 + win_df.loc[m_w, "csi300_daily_ret"].fillna(0.0).to_numpy(float))) - 1.0) * 100.0
        c1000_ret = (float(np.prod(1.0 + win_df.loc[m_w, "csi1000_cc_ret"].fillna(0.0).to_numpy(float))) - 1.0) * 100.0

        tb = base_tr[base_tr["buy_date"].between(s_dt, e_dt)]
        kb = {(r.buy_date, r.code, r.strategy): r for r in tb.itertuples(index=False)}

        for rname, tr_r in rep_rules.items():
            st_ep = calc_ep_stats(tr_r, c300_ret, c1000_ret, s_dt, e_dt)
            ep_rows.append({
                "episode": ep_id, "type": ep_type, "start": s_dt, "end": e_dt,
                "csi300_pct": round(c300_ret, 2), "csi1000_pct": round(c1000_ret, 2),
                "rule": rname, **st_ep,
            })

            if rname != "BASE_V22":
                tn = tr_r[tr_r["buy_date"].between(s_dt, e_dt)]
                kn = {(r.buy_date, r.code, r.strategy): r for r in tn.itertuples(index=False)}
                for k in sorted(set(kb) - set(kn)):
                    r = kb[k]
                    tg = tag_lu.get(k, {})
                    diff_rows.append({
                        "episode": ep_id, "type": ep_type, "rule": rname, "diff_type": "CUT_REMOVED",
                        "buy_date": r.buy_date, "exit_date": r.exit_date, "strategy": r.strategy,
                        "code": r.code, "name": r.name, "score": round(float(r.score), 1),
                        "ret_pct": round(float(r.net_ret) * 100.0, 2),
                        "primary_fam": tg.get("pfam", ""), "hyped_fam": tg.get("hfam", ""),
                        "m1_kpl5": tg.get("kpl5", ""), "m2_tech_growth": tg.get("m2tg", ""),
                        "kpl_tags": tg.get("tags", ""),
                    })
                for k in sorted(set(kn) - set(kb)):
                    r = kn[k]
                    tg = tag_lu.get(k, {})
                    diff_rows.append({
                        "episode": ep_id, "type": ep_type, "rule": rname, "diff_type": "ADDED_ROTATED_IN",
                        "buy_date": r.buy_date, "exit_date": r.exit_date, "strategy": r.strategy,
                        "code": r.code, "name": r.name, "score": round(float(r.score), 1),
                        "ret_pct": round(float(r.net_ret) * 100.0, 2),
                        "primary_fam": tg.get("pfam", ""), "hyped_fam": tg.get("hfam", ""),
                        "m1_kpl5": tg.get("kpl5", ""), "m2_tech_growth": tg.get("m2tg", ""),
                        "kpl_tags": tg.get("tags", ""),
                    })

    ep_df = pd.DataFrame(ep_rows)
    diff_df = pd.DataFrame(diff_rows)
    ep_df.to_csv(f"{pc.OUT_DIR}/episode_forensics.csv", index=False)
    diff_df.to_csv(f"{pc.OUT_DIR}/episode_trade_diffs.csv", index=False)

    # 2. Dual-Scissors Audit on ALL entry variants beating baseline 5Y NAV (> 4.1655e9)
    ef = pd.read_csv(f"{pc.OUT_DIR}/entry_filter_grid.csv")
    winners = ef[ef["FULL_5Y_nav"] > 4.165512e9].copy()
    subopt_all = pd.concat(list(u["subopt_pools"].values()), ignore_index=True)
    for wcol in ["win_a_s1", "win_a_s1_75", "win_b_h60", "win_b_dyn", "win_c_20d", "win_c_60d"]:
        subopt_all[wcol] = subopt_all["buy_date"].map(win_lu[wcol].to_dict()).fillna(False)

    ACTION_MAP = {
        "M2_TechGrowth": ("filter", lambda d: d["m2_tech_growth"].to_numpy(bool)),
        "M12_KPL5_or_Tech": ("filter", lambda d: (d["m1_kpl_top5"] | d["m2_tech_growth"]).to_numpy(bool)),
        "M2_TechOr20cm": ("filter", lambda d: d["m2_tech_or_20cm"].to_numpy(bool)),
        "M2_AntiOldCyc": ("filter", lambda d: d["m2_anti_old_cyc"].to_numpy(bool)),
        "M4_Ban_NonM2_2to3": ("filter", lambda d: ((d["strategy"] != "2to3") | d["m2_tech_growth"]).to_numpy(bool)),
        "M4_Ban_NonM1_2to3": ("filter", lambda d: ((d["strategy"] != "2to3") | d["m1_kpl_top5"]).to_numpy(bool)),
        "M4_Ban_2to3": ("filter", lambda d: (d["strategy"] != "2to3").to_numpy(bool)),
        "M4_No2to3_NoPry": ("filter", lambda d: (~d["strategy"].isin(["2to3", "pry"])).to_numpy(bool)),
        "M4_Relax_Subopt_LC80": ("relax_lc80", None),
    }
    WIN_COL_MAP = {
        "A_S1": "win_a_s1", "A_S1_75": "win_a_s1_75",
        "B_H60": "win_b_h60", "B_Dyn": "win_b_dyn",
        "C_20d": "win_c_20d", "C_60d": "win_c_60d",
    }

    ds_rows = []
    for r in winners.itertuples(index=False):
        w_col = WIN_COL_MAP[r.window]
        act_t, fc = ACTION_MAP[r.action]
        if act_t == "filter":
            def _k(d, wc=w_col, fn=fc):
                return (~d[wc].to_numpy(bool)) | fn(d)
            if r.arch == "ArchA_Master581":
                tr_new = s2.run_arch_a_sim(master_581, _k(master_581), cal_5y)["trades_df"]
            else:
                mb = s2.build_arch_b_master(c_p2, pools_ext_tags, df45, ut, keep_fn=_k, filter_ut=True)
                tr_new = p5.run_priority_sim(mb, p5.make_engine_s2c_rank_fn({"4to5_S120": 900, "4to5_114_119": 900}), cal_5y, allow_untrig=True)["trades_df"]
        else:
            ext_df = subopt_all[subopt_all[w_col] & subopt_all["m2_tech_growth"] & (subopt_all["mcap_yi_t1"].fillna(0.0) >= 80.0)]
            tr_new = s2.run_arch_a_sim(master_581, np.ones(len(master_581), dtype=bool), cal_5y, extra_df=ext_df, extra_rank=950)["trades_df"]

        for wn, s_d, e_d in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("IS_2124", "2021-11-16", "2024-12-31"), ("OOS_2526", "2025-01-01", "2026-11-16")]:
            tb = base_tr[base_tr["buy_date"].between(s_d, e_d)]
            tn = tr_new[tr_new["buy_date"].between(s_d, e_d)]
            nb = float(np.prod(1.0 + tb["net_ret"]))
            nn = float(np.prod(1.0 + tn["net_ret"]))
            kb_w = {(x.buy_date, x.code, x.strategy): x for x in tb.itertuples(index=False)}
            kn_w = {(x.buy_date, x.code, x.strategy): x for x in tn.itertuples(index=False)}
            rem = [kb_w[k] for k in sorted(set(kb_w) - set(kn_w))]
            add = [kn_w[k] for k in sorted(set(kn_w) - set(kb_w))]
            raw_m = nn / nb
            worst_r = min(rem, key=lambda x: float(x.net_ret)) if rem else None
            best_a = max(add, key=lambda x: float(x.net_ret)) if add else None
            ex_w = raw_m * (1.0 + float(worst_r.net_ret)) if (worst_r and float(worst_r.net_ret) < 0) else raw_m
            ex_b = raw_m / (1.0 + float(best_a.net_ret)) if (best_a and float(best_a.net_ret) > 0) else raw_m
            ex_both = ex_w / (1.0 + float(best_a.net_ret)) if (best_a and float(best_a.net_ret) > 0) else ex_w
            ds_rows.append({
                "arch": r.arch, "window": r.window, "action": r.action, "eval_win": wn,
                "raw_mult": round(raw_m, 4), "ex_best_add": round(ex_b, 4),
                "ex_worst_crowd": round(ex_w, 4), "ex_both": round(ex_both, 4),
                "pass_ex_both_gt1": bool(ex_both > 1.0),
                "best_add": f"{best_a.buy_date} {best_a.code} {best_a.name} ({best_a.net_ret*100:+.1f}%)" if best_a else "",
                "worst_rem": f"{worst_r.buy_date} {worst_r.code} {worst_r.name} ({worst_r.net_ret*100:+.1f}%)" if worst_r else "",
            })
    ds_df = pd.DataFrame(ds_rows)
    ds_df.to_csv(f"{pc.OUT_DIR}/dual_scissors_audit.csv", index=False)

    # Check if ANY entry variant passes Dual-Scissors ex_both > 1.0 in BOTH FULL_5Y and IS_2124 and OOS_2526
    piv_ds = ds_df.pivot(index=["arch", "window", "action"], columns="eval_win", values="ex_both")
    all_pass = piv_ds[(piv_ds["FULL_5Y"] > 1.0) & (piv_ds["IS_2124"] > 1.0) & (piv_ds["OOS_2526"] > 1.0)]
    print(f"[Step3 Episode & Dual-Scissors DONE in {time.time() - t0:.1f}s]")
    print(f"  Episodes rows={len(ep_df)}, Trade diffs rows={len(diff_df)}, Dual-Scissors rows={len(ds_df)}")
    print(f"  Entry variants passing ex_both > 1.0 simultaneously in FULL_5Y + IS_2124 + OOS_2526: {len(all_pass)}")
    if len(all_pass):
        print(all_pass.to_string())


if __name__ == "__main__":
    main()
