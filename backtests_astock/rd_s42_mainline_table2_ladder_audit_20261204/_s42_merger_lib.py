#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s42_merger_lib.py — Exact S4.2 (4to5 > 1to2) 9-strategy single-slot merger over 2021-2026."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent
S41_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
for _p in (OUT_DIR, S41_DIR, YF_DIR, V22_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s42_sim_audit as ssa  # noqa: E402
import _s42_variants as sv  # noqa: E402
import _v22_engine as v22  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import step2_run_ladder_legs_audit as s2_lad  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402

S42_PRIO = {
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0, "s_20cm_l4_v11": 13.0, "s_20cm_l2_inst": 13.0, "s_20cm_l1_lowopen": 13.0,
}


def _assign_tier(strat: str, sc: float) -> str:
    if strat == "1to2":
        return "1to2_S(>=340)" if sc >= 340 else ("1to2_A(304.8-339.9)" if sc >= 304.8 else "1to2_FB(295-304.7)")
    if strat == "2to3":
        return "2to3_S(>=96)" if sc >= 96 else "2to3_A(90-95)"
    if strat == "3to4":
        return "3to4_S(>=102)" if sc >= 102 else "3to4_A(90-101)"
    return "4to5_SJ114_7f_DtDefer"


def build_s42_override_df(
    bundle: dict[str, Any],
    b_s41: dict[str, Any],
    bps_lu: dict[tuple[str, str], float],
    overrides: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build S4.2 df30/df80 preserving V25.0 exits from b_s41 for unchanged trades,
    while applying exact full-pool variant selection + TF causal sims for overridden legs.
    """
    d30_base, d80_base = b_s41["df30_9"].copy(), b_s41["df80_9"].copy()
    if not overrides:
        return d30_base, d80_base

    ref30_lu = {
        (str(r["sid"]), str(r["buy_date"])[:10], str(r["code6"]).zfill(6), bool(r["is_untrig"])): r
        for r in d30_base.to_dict("records")
    }
    ref80_lu = {
        (str(r["sid"]), str(r["buy_date"])[:10], str(r["code6"]).zfill(6), bool(r["is_untrig"])): r
        for r in d80_base.to_dict("records")
    }

    keep30 = d30_base[~d30_base["sid"].isin([f"s_{s}" for s in overrides])].copy()
    keep80 = d80_base[~d80_base["sid"].isin([f"s_{s}" for s in overrides])].copy()
    add30, add80 = [], []

    for strat, var_name in overrides.items():
        sid = f"s_{strat}"
        if strat == "1to2":
            p5y = bundle["pools"]["1to2"]["df_5y"]
            cal_v22 = bundle["pools"]["1to2"]["cal_5y_v22"]
            d5, m5, _ = sv.compute_delta_mask(p5y, "1to2", var_name, bundle["dev_thresholds"])
            sc5 = p5y["orig_score"].to_numpy(float) + d5
            _, sdf5 = v22.eng.cm.sim_strategy("1to2", p5y, sc5, mask=m5, wf_only=False)
            if not sdf5.empty:
                sdf5["sc_adj_clean"] = sdf5["_sc_adj"]
                for r in sdf5.itertuples(index=False):
                    bd, c6, sc = str(r.dt)[:10], str(r.c6).zfill(6), float(r.sc_adj_clean)
                    k = (sid, bd, c6, False)
                    if k in ref30_lu:
                        add30.append({**ref30_lu[k], "score": sc, "tier": _assign_tier(strat, sc)})
                        add80.append({**ref80_lu[k], "score": sc, "tier": _assign_tier(strat, sc)})
                    else:
                        segs = getattr(r, "mtm_5y_030", [])
                        p30 = [[cal_v22[int(ti)], float(m)] for ti, m in segs if 0 <= int(ti) < len(cal_v22)]
                        r30, r80 = float(r.net_ret_030), float(r.net_ret_080)
                        rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
                        p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
                        rec = {"buy_date": bd, "buy_hhmm": int(r.buy_hhmm), "exit_date": str(r.exit_date)[:10],
                               "exit_hhmm": int(getattr(r, "exit_hhmm", 1500)), "code6": c6, "name": str(r.name),
                               "strategy": strat, "sid": sid, "tier": _assign_tier(strat, sc), "score": sc,
                               "is_untrig": False, "tie_amt_bps": bps_lu.get((bd, c6), 0.0), "open_pct": float(r.open_pct)}
                        add30.append({**rec, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)})
                        add80.append({**rec, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})
            m_t1 = p5y["elig_t1"].to_numpy(bool) & (sc5 >= p5y["thr_vec"].to_numpy(float))
            m_t2 = p5y["elig_t2"].to_numpy(bool)
            m_mon = p5y["elig_mon"].to_numpy(bool) & (sc5 >= p5y["thr_vec"].to_numpy(float))
            m_dom = p5y["elig_dom295"].to_numpy(bool) & ((sc5 - p5y["sc_t3_pen"].to_numpy(float)) >= 295.0)
            ut_mask = (m_t1 | m_t2 | m_mon | m_dom) & m5 & (~p5y["sim_ok"].to_numpy(bool))
            for idx in np.flatnonzero(ut_mask):
                rr = p5y.iloc[idx]
                bd, c6, sc = str(rr["dt"])[:10], str(rr["c6"]).zfill(6), float(sc5[idx])
                rec = {"buy_date": bd, "buy_hhmm": 935, "exit_date": bd, "exit_hhmm": 1130, "code6": c6, "name": str(rr["name"]),
                       "strategy": strat, "sid": sid, "tier": _assign_tier(strat, sc), "score": sc,
                       "is_untrig": True, "tie_amt_bps": bps_lu.get((bd, c6), 0.0), "open_pct": float(rr["open_pct"]),
                       "net_ret": 0.0, "mtm_pairs_json": "[]"}
                add30.append(rec); add80.append(rec)
            ptf = bundle["pools"]["1to2"]["df_tf"]
            dtf, mtf, _ = sv.compute_delta_mask(ptf, "1to2", var_name, bundle["dev_thresholds"])
            sctf = ptf["score"].to_numpy(float) + dtf
            for idx in np.flatnonzero(mtf & (sctf >= ptf["thr_eff"].to_numpy(float))):
                rr = ptf.iloc[idx]
                bd, c6, sc = str(rr["dt"])[:10], str(rr["c6"]).zfill(6), float(sctf[idx])
                untr = bool(rr["is_untrig"])
                k = (sid, bd, c6, untr)
                if k in ref30_lu:
                    add30.append({**ref30_lu[k], "score": sc, "tier": _assign_tier(strat, sc)})
                    add80.append({**ref80_lu[k], "score": sc, "tier": _assign_tier(strat, sc)})
                else:
                    p30 = [] if untr else rr["mtm_pairs_030"]
                    r30 = 0.0 if untr else float(rr["net_ret_030"])
                    r80 = 0.0 if untr else float(rr["net_ret_080"])
                    rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
                    p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
                    rec = {"buy_date": bd, "buy_hhmm": int(rr["buy_hhmm"]), "exit_date": str(rr["exit_dt"])[:10],
                           "exit_hhmm": int(rr["exit_hhmm"]), "code6": c6, "name": str(rr["name"]),
                           "strategy": strat, "sid": sid, "tier": _assign_tier(strat, sc), "score": sc,
                           "is_untrig": untr, "tie_amt_bps": bps_lu.get((bd, c6), 0.0), "open_pct": float(rr["open_pct"])}
                    add30.append({**rec, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)})
                    add80.append({**rec, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})
        else:
            sub, _ = ssa.apply_variant_pool(bundle, strat, var_name)
            if strat in ("2to3", "3to4"):
                ev_s = s2_lad._simulate_ladder_single_slot(sub, strat, bundle["cal"], bundle["c300"], bundle["c1k"])
                sub_use = ev_s["_picked"]
            else:
                sub_use = sub
            for r in sub_use.to_dict("records"):
                bd, c6, sc = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(r["_sc_use"])
                k = (sid, bd, c6, False)
                if k in ref30_lu:
                    add30.append({**ref30_lu[k], "score": sc, "tier": _assign_tier(strat, sc)})
                    add80.append({**ref80_lu[k], "score": sc, "tier": _assign_tier(strat, sc)})
                else:
                    p30 = r["mtm_pairs_030"]
                    r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
                    rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
                    p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
                    rec = {"buy_date": bd, "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                           "exit_hhmm": int(r["exit_hhmm"]), "code6": c6, "name": str(r["name"]),
                           "strategy": strat, "sid": sid, "tier": _assign_tier(strat, sc), "score": sc,
                           "is_untrig": False, "tie_amt_bps": bps_lu.get((bd, c6), 0.0), "open_pct": float(r.get("open_pct", 0.0))}
                    add30.append({**rec, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)})
                    add80.append({**rec, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})
            if strat == "3to4":
                ut34 = d30_base[(d30_base["sid"] == "s_3to4") & d30_base["is_untrig"]].copy()
                if not ut34.empty:
                    df34_all = bundle["pools"]["3to4"]["df_all"]
                    t2_lu = {(str(x["dt"])[:10], str(x["c6"]).zfill(6)): x for x in df34_all.to_dict("records")}
                    for rec in ut34.to_dict("records"):
                        t2r = t2_lu.get((str(rec["buy_date"])[:10], str(rec["code6"]).zfill(6)))
                        if t2r is not None:
                            dv, mv, _ = sv.compute_delta_mask(pd.DataFrame([t2r]), "3to4", var_name, bundle["dev_thresholds"])
                            if bool(mv[0]) and (float(rec["score"]) + float(dv[0]) >= 90.0):
                                add30.append({**rec, "score": float(rec["score"]) + float(dv[0])})
                                add80.append({**rec, "score": float(rec["score"]) + float(dv[0])})
                        else:
                            add30.append(rec); add80.append(rec)

    d30_out = pd.concat([keep30, pd.DataFrame(add30)], ignore_index=True) if add30 else keep30
    d80_out = pd.concat([keep80, pd.DataFrame(add80)], ignore_index=True) if add80 else keep80
    return d30_out, d80_out


def sim_2124_legacy_s42(
    bundle: dict[str, Any],
    d30: pd.DataFrame,
    d80: pd.DataFrame,
) -> dict[str, Any]:
    """Run exact S4.2 single-slot merger on 2021-11-16..2024-12-31 (6 legacy strategies)."""
    cal_all = bundle["cal"]
    cal = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    rank_fn = s2b.make_custom_rank_key(S42_PRIO, "s4_default", None)

    def _run(df_src: pd.DataFrame) -> tuple[float, int, float, float, float, pd.DataFrame]:
        sub = df_src[(df_src["buy_date"] >= "2021-11-16") & (df_src["buy_date"] <= "2024-12-31")].copy()
        by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sub.to_dict("records"):
            by_dt[str(r["buy_date"])[:10]].append(r)
        taken = []
        cur_ed, cur_eh = "", 0
        for dt in cal:
            elig = [r for r in by_dt.get(dt, []) if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if not elig:
                continue
            elig.sort(key=lambda r: rank_fn(r, dt, None))
            ch = elig[0]
            if bool(ch.get("is_untrig", False)):
                cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                continue
            segs = json.loads(ch["mtm_pairs_json"]) if isinstance(ch["mtm_pairs_json"], str) else ch["mtm_pairs_json"]
            rec = dict(ch)
            rec["mtm_segs"] = [(d2i[str(ds)[:10]], float(m)) for ds, m in segs if str(ds)[:10] in d2i]
            taken.append(rec)
            cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])

        dm = np.ones(T, dtype=np.float64)
        for rec in taken:
            for ti, mv in rec["mtm_segs"]:
                if 0 <= ti < T:
                    dm[ti] *= float(mv)
        dr = dm - 1.0
        nav = float(np.prod(1.0 + dr))
        cv = np.cumprod(1.0 + dr)
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0) if len(cv) else 0.0
        rets = np.array([float(r["net_ret"]) for r in taken], dtype=float)
        wr = float(np.mean(rets > 0) * 100.0) if len(rets) else 0.0
        sr = np.sort(rets)
        ex3 = float(np.mean(sr[:-3]) * 100.0) if len(sr) > 3 else (float(np.mean(sr) * 100.0) if len(sr) else 0.0)
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "mtm_pairs_json")} for r in taken])
        return round(nav, 4), len(taken), round(wr, 2), round(ex3, 2), round(mdd, 2), tdf

    nav30, n, wr, ex3, mdd30, tdf30 = _run(d30)
    nav80, _, _, ex3_80, mdd80, _ = _run(d80)
    return {
        "n": n, "wr_pct": wr, "ex3_pct": ex3, "ex3_80_pct": ex3_80,
        "nav": nav30, "nav_80bps": nav80, "mdd_pct": mdd30, "mdd_80_pct": mdd80,
        "tdf": tdf30,
    }
