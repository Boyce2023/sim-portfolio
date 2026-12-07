#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s7b_eval_4to5.py — 5Y + TF 4to5 1-for-1 KPL plate_3b_cnt & holding Elo replacement."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _s7b_common import AUDIT_DIR, CUTOFF, SIM, sim_single_slot_s42

S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
SCRIPTS_DIR = SIM / "scripts"
for _p in (S42_LAD_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s42_pool_lib as spl  # noqa: E402
import fast_4to5_today as f45  # noqa: E402
import replay_helpers as rh  # noqa: E402


def _eval_4to5_tf(
    tr45: dict[str, Any],
    p_trib: dict[str, Any],
    tf_030: dict,
    tf_080: dict,
    s3_by_dt: dict[str, set[str]],
    use_new_kpl: bool,
) -> pd.DataFrame:
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    tf30_45 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("4to5", [])}
    tf80_45 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("4to5", [])}

    p3b_map = tr45["plate_3b_map"]
    raw_rows, need_sim = [], set()
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        c45 = json.loads((tmp / f"day_{sdt}" / "4to5_premarket_cache.json").read_text(encoding="utf-8"))
        cands = c45.get("candidates") or []
        if not cands:
            continue
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c_upd = []
        for c in cands:
            c2 = dict(c)
            c6 = str(c2["code"]).zfill(6)
            if use_new_kpl:
                c2["plate_3b_cnt"] = int(p3b_map.get((sdt, c6), 0))
            c_upd.append(c2)
        cands = c_upd
        q_items = []
        for c in cands:
            c6 = str(c["code"]).zfill(6)
            rq = q.get(c6, {})
            op_px = float(rq.get("open", 0.0) or 0.0)
            op_pct = float(rq.get("opct", -1.0)) if op_px > 0 else -1.0
            yz = bool(rq.get("is_yizi", False))
            q_items.append((c, c6, op_px, op_pct, yz))
        non_yz = [op_pct for _, _, op_px, op_pct, yz in q_items if (not yz) and op_px > 0 and op_pct < 0.098]
        b4_rival = len(non_yz)
        top_op = max(non_yz, default=-9.99)
        for c, c6, op_px, op_pct, yz in q_items:
            is_top1 = bool((not yz) and op_px > 0 and op_pct >= top_op - 1e-6)
            ev = f45.score_fixed_4to5_row(c, open_px=op_px, open_pct=op_pct, is_yizi_open=yz, is_top1_4b_open=is_top1, b4_rival_cnt=b4_rival, threshold=114)
            if bool(ev["passed"]):
                if (bdt, c6) not in tf30_45:
                    need_sim.add(c6)
                raw_rows.append({"dt": bdt, "c6": c6, "name": str(c.get("name", c6)), "score": float(ev["score"]), "open_pct": op_pct, "buy_px": op_px})

    if not raw_rows:
        return pd.DataFrame()
    cache_sim = spl._build_tf_sim_context(p_trib, need_sim)
    cal_set = set(p_trib["tf_data_full"]["cal_w"])
    out = []
    for r in raw_rows:
        key = (r["dt"], r["c6"])
        if key in tf30_45:
            t3 = tf30_45[key]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80_45.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
            out.append({
                "dt": r["dt"], "exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]),
                "exit_hhmm": int(t3["exit_hhmm"]), "c6": r["c6"], "name": r["name"], "score": r["score"],
                "_sc_use": r["score"], "thr_eff": 114.0, "net_ret_030": r30, "net_ret_080": r80,
                "mtm_pairs_030": p30, "sort_key_extra": (0.0, 0.0), "open_pct": r["open_pct"],
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
        else:
            s30, s80 = spl._sim_tf_one("4to5", r["dt"], r["c6"], r["name"], r["score"], r["open_pct"] * 100.0, 925, r["buy_px"], 0.0, cache_sim, cal_set)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            out.append({
                "dt": r["dt"], "exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]),
                "exit_hhmm": int(s30["exit_hhmm"]), "c6": r["c6"], "name": r["name"], "score": r["score"],
                "_sc_use": r["score"], "thr_eff": 114.0, "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]),
                "mtm_pairs_030": p30, "sort_key_extra": (0.0, 0.0), "open_pct": r["open_pct"],
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
    return pd.DataFrame(out)


def _check_4to5_holding_elo_flips(
    df_hist: pd.DataFrame,
    tr45_old: dict[str, Any],
    tr45_new: dict[str, Any],
    states_4to5: dict[tuple[str, str], dict[str, dict[str, Any]]],
    prev_td: dict[str, str],
) -> list[dict[str, Any]]:
    elo_o, elo_n = tr45_old["kpl_stock_elo"], tr45_new["kpl_stock_elo"]
    flips = []
    for r in df_hist[df_hist["score"] >= 108.0].itertuples(index=False):
        st_map = states_4to5.get((str(r.dt), str(r.c6)), {})
        for hdt, st_v in st_map.items():
            if hdt < CUTOFF:
                continue
            d_prev = prev_td.get(hdt, "")
            eo = float(elo_o.get((str(r.c6), d_prev), 100.0))
            en = float(elo_n.get((str(r.c6), d_prev), 100.0))
            if (eo >= 135.0) != (en >= 135.0):
                flips.append({"buy_date": r.dt, "c6": r.c6, "hold_dt": hdt, "elo_old": round(eo, 2), "elo_new": round(en, 2), "orig_xf21": bool(st_v.get("xf21_135", False))})
    return flips


def run_4to5_replacement(
    s42: dict[str, Any],
    p_trib: dict[str, Any],
    ra_full: dict[str, Any],
    tf_030: dict,
    tf_080: dict,
    tr45_old: dict[str, Any],
    tr45_new: dict[str, Any],
    all_dts: list[str],
    s3_by_dt: dict[str, set[str]],
) -> dict[str, Any]:
    prev_td = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    df45 = p_trib["df45_full"].copy()
    df45["dt"] = df45["buy_date"].astype(str).str[:10]
    df45["c6"] = df45["c6"].astype(str).str.zfill(6)
    g45 = df45[(df45["dt"] <= "2026-11-11") & df45["gate_ok"].astype(bool)].copy().reset_index(drop=True)
    g45["sig_dt"] = g45["dt"].map(prev_td)

    p3b_o = np.array([tr45_old["plate_3b_map"].get((r.sig_dt, r.c6), 0) for r in g45.itertuples(index=False)], dtype=int)
    p3b_n = np.array([tr45_new["plate_3b_map"].get((r.sig_dt, r.c6), 0) for r in g45.itertuples(index=False)], dtype=int)
    pen_o = np.where(p3b_o >= 1, -6.0, 0.0)
    pen_n = np.where(p3b_n >= 1, -6.0, 0.0)
    assert np.all(pen_o[g45["dt"] < CUTOFF] == pen_n[g45["dt"] < CUTOFF]), "4to5 pre-cutoff drift!"

    h_old_all = spl._format_5y_4to5(g45)
    h_old_all["p3b_cnt"], h_old_all["sig_dt"] = p3b_o, g45["sig_dt"].values
    h_old_all["_sc_use"] = h_old_all["score"].astype(float)

    h_new_all = h_old_all.copy()
    h_new_all["score"] = g45["orig_score"].to_numpy(float) - pen_o + pen_n
    h_new_all["_sc_use"] = h_new_all["score"].astype(float)
    h_new_all["p3b_cnt"] = p3b_n

    elo_flips = _check_4to5_holding_elo_flips(h_old_all, tr45_old, tr45_new, ra_full["c_assets_aug"]["states_4to5"], prev_td)

    tf_old = _eval_4to5_tf(tr45_old, p_trib, tf_030, tf_080, s3_by_dt, use_new_kpl=False)
    tf_new = _eval_4to5_tf(tr45_new, p_trib, tf_030, tf_080, s3_by_dt, use_new_kpl=True)

    pass_old = pd.concat([h_old_all[h_old_all["score"] >= 114.0], tf_old], ignore_index=True)
    pass_new = pd.concat([h_new_all[h_new_all["score"] >= 114.0], tf_new], ignore_index=True)
    cal, c300, c1k = s42["cal"], s42["c300"], s42["c1k"]
    ev_old = sim_single_slot_s42(pass_old, "4to5", cal, c300, c1k)
    ev_new = sim_single_slot_s42(pass_new, "4to5", cal, c300, c1k)

    return {
        "pass_old": pass_old, "pass_new": pass_new,
        "ev_old": ev_old, "ev_new": ev_new,
        "hist_p3b_flips": g45[pen_o != pen_n][["dt", "c6", "name", "orig_score", "net_ret_030"]].assign(
            p3b_old=p3b_o[pen_o != pen_n], p3b_new=p3b_n[pen_o != pen_n], new_score=h_new_all.loc[pen_o != pen_n, "score"].values
        ).to_dict("records"),
        "holding_elo_flips": elo_flips,
    }
