#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
stage1_collision_anatomy.py
Stage 1: Full Empty-Slot Cross-Strategy Collision Anatomy (The Ground Truth)
for V23.2 8-strategy single-slot engine across FULL_5Y / IS / OOS / VAULT.
Zero yfinance (D12). Read-only on upstream caches.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"

for _p in (DEEP_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _sim_engine as sim  # noqa: E402


def win_tags(dt: str) -> list[str]:
    tags = ["FULL_5Y"]
    if dt <= "2024-12-31":
        tags.append("IS_21_24")
    else:
        tags.append("OOS_25_26")
    if dt >= "2025-07-01":
        tags.append("VAULT_25H2_26")
    if "2025-01-01" <= dt <= "2025-12-31":
        tags.append("Y2025")
    if dt >= "2026-01-01":
        tags.append("Y2026")
    return tags


def trace_v232_collisions(
    cal: list[str], px: dict[str, Any], vp_v232: dict[str, Any], fee_mode: str = "030"
) -> dict[str, Any]:
    """
    Trace V23.2 execution day-by-day using the EXACT queue order from `_sim_engine`,
    recording every empty-slot / jiushi-preempt collision and all competing strategies.
    """
    ranks = {
        "3to4": 1, "high": 2, "pry": 3, "2to3": 4, "1to2": 5, "20cm": 6, "4to5": 7, "jiushi": 8
    }
    by_dt_b, by_dt_e, by_dt_j = sim._prep_v23_queues(
        vp_v232, fee_mode=fee_mode, allowed_strats=set(sim.V23_STRATS),
        strat_rank_map=ranks, use_v23_native_order=True,
    )

    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0
    taken: list[dict[str, Any]] = []
    collision_events: list[dict[str, Any]] = []
    day_stats: list[dict[str, Any]] = []

    for dt in cal:
        grp_b = by_dt_b.get(dt, [])
        grp_e = by_dt_e.get(dt, [])
        grp_j = by_dt_j.get(dt, [])

        if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
            cur_hold = None

        is_jiushi_hold = cur_hold is not None and cur_hold["strategy"] == "jiushi" and dt > cur_hold["buy_date"]
        preempted_today = False
        preempt_cands: list[dict[str, Any]] = []

        if is_jiushi_hold:
            held_codes = set(str(cur_hold["code6"]).split("|"))
            for cand in grp_b + grp_e:
                if ranks[cand["strategy"]] >= ranks["jiushi"]:
                    continue
                if str(cand["code6"]) in held_codes:
                    continue
                is_ut = bool(cand.get("is_untrig", False))
                tier_s = str(cand.get("tier", ""))
                if (not is_ut) or (tier_s in {"3to4_S(>=102)", "high_S(>=96)"}):
                    preempt_cands.append(cand)
            if preempt_cands:
                pc = preempt_cands[0]
                is_0925_k = (int(pc["buy_hhmm"]) <= 925) or (str(pc.get("tier", "")) in {"3to4_S(>=102)", "high_S(>=96)"})
                eh_ex = 925 if is_0925_k else int(pc["buy_hhmm"])
                ok_sell, new_ret, _ = sim._recompute_jiushi_preempt(
                    px, cur_hold, dt, eh_ex, fee_rt=float(fee_mode) / 10000.0,
                    preempt_extra_bps=0.0, cal_target=cal, require_open_sellable=True,
                )
                if ok_sell:
                    preempted_today = True
                    cur_hold = None
                    cur_ed = dt
                    cur_eh = 924 if is_0925_k else (int(pc["buy_hhmm"]) - 1)

        # Eligible morning candidates on day dt given current slot clearance (cur_ed, cur_eh)
        slot_open_0925 = (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and 925 > cur_eh)
        slot_open_intra = (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and cur_eh <= 925)

        elig_b = [r for r in grp_b if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        elig_e = [r for r in grp_e if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        elig_j = [r for r in grp_j if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]

        all_elig = elig_b + elig_e + elig_j
        # Collapse to best-in-strategy (in case ep45 has >1 row on same day)
        seen_st = set()
        uniq_elig = []
        for r in all_elig:
            if r["strategy"] not in seen_st:
                seen_st.add(r["strategy"])
                uniq_elig.append(r)

        winner = uniq_elig[0] if uniq_elig else None
        n_strats = len(uniq_elig)
        day_stats.append({
            "date": dt,
            "slot_open_0925": slot_open_0925,
            "slot_open_intra": slot_open_intra,
            "preempted_jiushi": preempted_today,
            "n_elig_strats": n_strats,
            "strats": [r["strategy"] for r in uniq_elig],
            "winner_strat": winner["strategy"] if winner else None,
            "winner_untrig": bool(winner.get("is_untrig", False)) if winner else False,
        })

        if n_strats >= 2:
            collision_events.append({
                "date": dt,
                "preempted_jiushi": preempted_today,
                "slot_open_0925": slot_open_0925,
                "winner": winner,
                "displaced": uniq_elig[1:],
                "all_cands": uniq_elig,
            })

        # Advance state identically to _sim_engine
        if winner is not None:
            if bool(winner.get("is_untrig", False)):
                cur_hold = None
                cur_ed, cur_eh = str(winner["exit_date"]), int(winner["exit_hhmm"])
            else:
                rec = dict(winner)
                if rec["exit_date"] > cal[-1]:
                    rec["exit_date"] = cal[-1]
                taken.append(rec)
                cur_hold = rec
                cur_ed, cur_eh = str(rec["exit_date"]), int(rec["exit_hhmm"])

    return {"taken": taken, "collisions": collision_events, "day_stats": day_stats}


def main() -> None:
    c_full = pickle.load(open(DEEP_DIR / "_cache/research_assets_full.pkl", "rb"))
    vp_v232 = pickle.load(open(CACHE_DIR / "vp_v232_full.pkl", "rb"))
    cal = c_full["cal_5y"]
    px = c_full["px"]

    tr_res = trace_v232_collisions(cal, px, vp_v232, fee_mode="030")
    assert len(tr_res["taken"]) == 273, f"Expected 273 trades, got {len(tr_res['taken'])}"

    ds_df = pd.DataFrame(tr_res["day_stats"])
    cols = tr_res["collisions"]

    print("================ 1. EMPTY-SLOT & COLLISION COUNTS BY WINDOW ================")
    win_summary = {}
    for wn in ["FULL_5Y", "IS_21_24", "OOS_25_26", "VAULT_25H2_26", "Y2025", "Y2026"]:
        sub = ds_df[ds_df["date"].apply(lambda d: wn in win_tags(d))]
        n_days = len(sub)
        n_empty_0925 = int(sub["slot_open_0925"].sum())
        n_empty_intra = int(sub["slot_open_intra"].sum())
        n_sig = int((sub["n_elig_strats"] >= 1).sum())
        n_coll = int((sub["n_elig_strats"] >= 2).sum())
        n_coll_3p = int((sub["n_elig_strats"] >= 3).sum())
        n_coll_preempt = int(((sub["n_elig_strats"] >= 2) & sub["preempted_jiushi"]).sum())
        win_summary[wn] = {
            "n_days": n_days,
            "n_empty_0925": n_empty_0925,
            "n_empty_intra": n_empty_intra,
            "n_signal_days": n_sig,
            "n_collision_days": n_coll,
            "n_collision_3plus": n_coll_3p,
            "n_collision_jiushi_preempt": n_coll_preempt,
            "coll_pct_of_signal": round(n_coll / max(1, n_sig) * 100.0, 1),
        }
        print(f"  {wn:14s} | days={n_days:4d} | empty_0925={n_empty_0925:3d} (intra={n_empty_intra:3d}) | sig_days={n_sig:3d} | coll>=2={n_coll:3d} ({n_coll/max(1,n_sig)*100:4.1f}%, >=3:{n_coll_3p:2d}, j_pre:{n_coll_preempt})")

    # 2. Pairwise (Winner, Displaced) Matrix
    print("\n================ 2. WINNER vs ALL-DISPLACED COLLISION PAIRS ================")
    pair_rows = []
    for ev in cols:
        dt = ev["date"]
        w = ev["winner"]
        w_st = w["strategy"]
        w_ut = bool(w.get("is_untrig", False))
        w_ret = float(w["net_ret"]) * 100.0
        w_sc = float(w["score"])
        for d_c in ev["displaced"]:
            d_st = d_c["strategy"]
            d_ut = bool(d_c.get("is_untrig", False))
            d_ret = float(d_c["net_ret"]) * 100.0
            d_sc = float(d_c["score"])
            for tg in win_tags(dt):
                pair_rows.append({
                    "win": tg, "date": dt,
                    "w_st": w_st, "w_tier": w.get("tier", w_st), "w_ut": w_ut, "w_bh": int(w["buy_hhmm"]), "w_sc": w_sc, "w_ret": w_ret,
                    "d_st": d_st, "d_tier": d_c.get("tier", d_st), "d_ut": d_ut, "d_bh": int(d_c["buy_hhmm"]), "d_sc": d_sc, "d_ret": d_ret,
                })
    pdf = pd.DataFrame(pair_rows)

    full_p = pdf[pdf["win"] == "FULL_5Y"]
    is_p = pdf[pdf["win"] == "IS_21_24"]
    oos_p = pdf[pdf["win"] == "OOS_25_26"]
    vlt_p = pdf[pdf["win"] == "VAULT_25H2_26"]

    # Build 8x8 count matrix (FULL_5Y)
    strats_ord = ["3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5", "jiushi"]
    mat_full = pd.crosstab(full_p["w_st"], full_p["d_st"]).reindex(index=strats_ord, columns=strats_ord, fill_value=0)
    print("\n[FULL_5Y 8x8 Winner (row) x Displaced (col) Collision Count Matrix (incl. >=3-way pairs)]:")
    print(mat_full.to_string())

    # Detailed pair summary (count in FULL/IS/OOS/VAULT + triggered-only returns)
    print("\n[Detailed Top Colliding Pairs (Winner -> Displaced), sorted by FULL_5Y count]:")
    grp_full = full_p.groupby(["w_st", "d_st"])
    pair_summary = []
    for (ws, ds_), g in grp_full:
        gi = is_p[(is_p["w_st"] == ws) & (is_p["d_st"] == ds_)]
        go = oos_p[(oos_p["w_st"] == ws) & (oos_p["d_st"] == ds_)]
        gv = vlt_p[(vlt_p["w_st"] == ws) & (vlt_p["d_st"] == ds_)]
        # Triggered vs untriggered counts
        n_w_ut = int(g["w_ut"].sum())
        n_d_ut = int(g["d_ut"].sum())
        # Realized mean ret on ALL (untrig=0%) and on TRIGGERED ONLY
        w_tr = g[~g["w_ut"]]["w_ret"]
        d_tr = g[~g["d_ut"]]["d_ret"]
        row_s = {
            "pair": f"{ws} > {ds_}",
            "n_full": len(g), "n_is": len(gi), "n_oos": len(go), "n_vault": len(gv),
            "w_ut": n_w_ut, "d_ut": n_d_ut,
            "w_mean_all": round(float(g["w_ret"].mean()), 2),
            "d_mean_all": round(float(g["d_ret"].mean()), 2),
            "w_mean_trig": round(float(w_tr.mean()), 2) if len(w_tr) else None,
            "d_mean_trig": round(float(d_tr.mean()), 2) if len(d_tr) else None,
            "is_w_all": round(float(gi["w_ret"].mean()), 2) if len(gi) else None,
            "is_d_all": round(float(gi["d_ret"].mean()), 2) if len(gi) else None,
            "oos_w_all": round(float(go["w_ret"].mean()), 2) if len(go) else None,
            "oos_d_all": round(float(go["d_ret"].mean()), 2) if len(go) else None,
        }
        pair_summary.append(row_s)
    pair_summary.sort(key=lambda x: x["n_full"], reverse=True)
    print(pd.DataFrame(pair_summary).to_string(index=False))

    # 3. Tier-level & Direct vs Intraday Conditional Fill-Rate Physics
    print("\n================ 3. INTRADAY CONDITIONAL ORDER FILL-RATE & OPPORTUNITY COST PHYSICS ================")
    blk = vp_v232["pools_by_fee"]["030"]
    all_pool = pd.concat([blk["pool6"], blk["ut_df"], blk["ep45"], blk["fangong"]], ignore_index=True)
    all_pool["is_untrig"] = all_pool["is_untrig"].fillna(False).astype(bool)
    all_pool["order_type"] = np.where(all_pool["buy_hhmm"] == 925, "0925_direct", "intraday_cond")
    all_pool["win_split"] = np.where(all_pool["buy_date"] <= "2024-12-31", "IS", "OOS")

    physics_rows = []
    for (st, tr, ot), g in all_pool.groupby(["strategy", "tier", "order_type"]):
        n_tot = len(g)
        n_trig = int((~g["is_untrig"]).sum())
        n_ut = int(g["is_untrig"].sum())
        fill_pct = round(n_trig / max(1, n_tot) * 100.0, 1)
        g_is = g[g["win_split"] == "IS"]
        g_oos = g[g["win_split"] == "OOS"]
        trig_g = g[~g["is_untrig"]]
        # Hold days for triggered
        hdays = []
        d2i_cal = {d: i for i, d in enumerate(cal)}
        for r in trig_g.itertuples(index=False):
            bi = d2i_cal.get(str(r.buy_date)[:10])
            ei = d2i_cal.get(str(r.exit_date)[:10])
            if bi is not None and ei is not None:
                hdays.append(max(1, ei - bi))
        avg_h = float(np.mean(hdays)) if hdays else 1.0
        mean_all = float(g["net_ret"].mean() * 100.0)
        mean_trig = float(trig_g["net_ret"].mean() * 100.0) if len(trig_g) else 0.0
        physics_rows.append({
            "strategy": st, "tier": tr, "order_type": ot,
            "n_tot": n_tot, "n_trig": n_trig, "n_ut": n_ut, "fill_pct": fill_pct,
            "is_n": len(g_is), "is_fill": round((~g_is["is_untrig"]).mean() * 100.0, 1) if len(g_is) else None,
            "oos_n": len(g_oos), "oos_fill": round((~g_oos["is_untrig"]).mean() * 100.0, 1) if len(g_oos) else None,
            "mean_trig_pct": round(mean_trig, 2),
            "mean_ev_pct": round(mean_all, 2),
            "avg_hold": round(avg_h, 2),
            "cert_adj_daily_pct": round((n_trig / max(1, n_tot)) * (mean_trig / max(1e-6, avg_h)), 2),
        })
    phys_df = pd.DataFrame(physics_rows).sort_values(["strategy", "order_type", "tier"])
    print(phys_df.to_string(index=False))

    # 4. Untriggered Tier-1 Preemption Forensic Audit (how often did 3to4_S/high_S leave cash idle while blocking 0925 buys?)
    print("\n================ 4. TIER-1 UNTRIGGERED PREEMPTION AUDIT (Idle Cash Opportunity Cost) ================")
    ut_preempts = [ev for ev in cols if bool(ev["winner"].get("is_untrig", False))]
    print(f"Total collision days where winner went UNTRIGGERED (cash left idle!): {len(ut_preempts)}")
    for ev in ut_preempts:
        w = ev["winner"]
        d_desc = ", ".join(
            f"{d['strategy']}({d.get('tier', '')}, sc={d['score']:.1f}, bh={d['buy_hhmm']}, ut={bool(d.get('is_untrig', False))}, ret={d['net_ret']*100:+.2f}%)"
            for d in ev["displaced"]
        )
        print(f"  {ev['date']} | WIN_UT: {w['strategy']}({w['tier']}, sc={w['score']:.1f}) -> BLOCKED: {d_desc}")

    # 5. Check how many empty-slot collision days exist where elig_pools has a signal NOT in pool6
    print("\n================ 5. UNCENSORED elig_pools CHECK ON V23.2 EMPTY-SLOT DAYS ================")
    p6_keys_by_st = defaultdict(set)
    for r in blk["pool6"].itertuples(index=False):
        p6_keys_by_st[r.strategy].add(str(r.buy_date)[:10])
    ut_keys_by_st = defaultdict(set)
    for r in blk["ut_df"].itertuples(index=False):
        ut_keys_by_st[r.strategy].add(str(r.buy_date)[:10])
    empty_0925_dts = set(ds_df[ds_df["slot_open_0925"]]["date"])
    for st in ["3to4", "high", "pry", "2to3", "1to2", "20cm"]:
        ep = c_full["elig_pools"][st]
        if st == "20cm":
            ep = ep[(ep["score_v231"] + ep["delta_thm"]) >= np.where(ep["buy_date"] < "2023-01-03", 82.0, 80.0)]
        ep_dts = set(ep["buy_date"].astype(str).str[:10])
        hidden_on_empty = sorted((ep_dts - p6_keys_by_st[st] - ut_keys_by_st[st]) & empty_0925_dts)
        print(f"  {st:5s}: ep_dates={len(ep_dts):3d}, hidden_from_pool6_on_V232_empty_0925_days={len(hidden_on_empty):2d} -> {hidden_on_empty[:8]}")

    out_stage1 = {
        "window_summary": win_summary,
        "matrix_full_5y": mat_full.to_dict(),
        "pair_summary": pair_summary,
        "fill_rate_physics": physics_rows,
        "ut_preemptions": [
            {
                "date": ev["date"],
                "winner_strat": ev["winner"]["strategy"],
                "winner_tier": ev["winner"].get("tier"),
                "winner_score": float(ev["winner"]["score"]),
                "displaced": [
                    {
                        "strat": d["strategy"], "tier": d.get("tier"),
                        "score": float(d["score"]), "buy_hhmm": int(d["buy_hhmm"]),
                        "is_untrig": bool(d.get("is_untrig", False)),
                        "net_ret_pct": round(float(d["net_ret"]) * 100.0, 2),
                    }
                    for d in ev["displaced"]
                ],
            }
            for ev in ut_preempts
        ],
    }
    (CACHE_DIR / "stage1_collision_anatomy.json").write_text(
        json.dumps(out_stage1, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[Stage 1 COMPLETE] Saved {CACHE_DIR / 'stage1_collision_anatomy.json'}")


if __name__ == "__main__":
    main()
