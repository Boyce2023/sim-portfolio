#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_4to5_pool.py — Build expanded 4to5 pool covering all open_pct [-1%,+8.5%] & hr_pit [0%,..] + TF cands."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import sys
import _t1_common as tc  # noqa: E402
from _s7b_common import AUDIT_DIR, SIM  # noqa: E402
if str(SIM / "backtests_astock2/p3_deep_100") not in sys.path:
    sys.path.insert(0, str(SIM / "backtests_astock2/p3_deep_100"))
import _s7b_eval_1to2 as e12  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import fast_4to5_today as f45  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import replay_helpers as rh  # noqa: E402
import step0b_build_34_45 as s0b  # noqa: E402
import w2_4to5_v20_scorecard as w45  # noqa: E402


def _num(val: Any, default: float = 0.0) -> float:
    return float(val) if (val is not None and not (isinstance(val, float) and np.isnan(val)) and pd.notna(val)) else default


def _clean_45_dict(r: dict[str, Any]) -> dict[str, Any]:
    zero_keys = {
        "d3_open_board_count", "open_board_count", "f_d4_quant_sell", "f52_d4_inst_sell",
        "f51_d4_lh_cnt", "plate_3b_cnt", "d4_mkt_nuke_cnt", "has_tox_notice", "has_stock_reg",
        "is_sole_4b", "is_top1_4b_open", "b4_rival_cnt", "mkt_max_board_prev", "dow", "buy_month",
    }
    out = {}
    for k, v in r.items():
        if k in zero_keys and pd.isna(v):
            out[k] = 0
        elif k == "to_ratio_d4_d3" and pd.isna(v):
            out[k] = 1.0
        elif k in ("tighter_headroom_pit", "px_d4", "lock_top10", "real_free_mcap", "d4_open_pct", "f47_reb_zt_r10") and pd.isna(v):
            out[k] = 0.0
        else:
            out[k] = v
    return out


def _score_45_atoms_from_master(r_raw: dict[str, Any], op_pct: float) -> tuple[float, dict[str, float]]:
    r = _clean_45_dict(r_raw)
    r["tighter_headroom_pit"] = max(_num(r_raw.get("tighter_headroom_pit"), 0.0), 0.12)
    r["open_pct"] = 0.045
    res = w45.score_single_4to5_row(r)
    if res["score"] < 0:
        return -999.0, {}
    hr = _num(r_raw.get("tighter_headroom_pit"), 0.0)
    f58 = 6.0 if hr >= 0.25 else (4.0 if hr >= 0.22 else 0.0)
    bd = res["breakdown"]
    d4_op = float(r.get("d4_open_pct", 0.0) or 0.0)
    d4_buy = bool(r.get("d4_buyable_open", True))
    d3_yz = bool(r.get("d3_prev_is_yizi", False))
    d4_s34 = float(r.get("d4_v34_score", -999.0) or -999.0)
    is_sole = int(r.get("is_sole_4b", 0) or 0) == 1
    obc = int(r.get("open_board_count", 0) or 0)
    d3_obc = int(r.get("d3_open_board_count", 0) or 0)
    to_r = float(r.get("to_ratio_d4_d3", 1.0) or 1.0)
    px_d4 = float(r.get("px_d4", 25.0) or 25.0)
    dow = int(r.get("dow", 2) or 2)
    is_mon = (dow == 1) or bool(r.get("is_post_holiday_or_mon_pit", False))
    mo = int(r.get("buy_month", 6) or 6)
    max_b = int(r.get("mkt_max_board_prev", 4) or 4)
    atoms = {
        "f45_f49_chip": float(bd["f49_chip"]),
        "f45_f58_headroom": f58,
        "f45_status_lead": float(bd["status_lead"]),
        "f45_rival_open": float(bd["rival_open"]),
        "f45_left_v34_sole": 5.0 if ((82.0 <= d4_s34 <= 89.0) and is_sole) else 0.0,
        "f45_left_held_34": 4.0 if bool(r.get("is_held_3to4", False)) else 0.0,
        "f45_left_yizi_sweet": 3.0 if (((d4_op > 0.092) or (not d4_buy) or d3_yz) and (0.020 <= op_pct <= 0.060)) else 0.0,
        "f45_left_obc_turn": 3.0 if ((obc >= 1) and (d3_obc >= 1) and (0.70 <= to_r <= 1.35)) else 0.0,
        "f45_lhb_quant_sell": -5.0 if int(r.get("f_d4_quant_sell", 0) or 0) >= 1 else 0.0,
        "f45_lhb_inst_sell": -3.0 if int(r.get("f52_d4_inst_sell", 0) or 0) >= 1 else 0.0,
        "f45_lhb_topyz_buy": -3.0 if bool(r.get("f50_d4_top_yz_new_buy", False)) else 0.0,
        "f45_lhb_lh3": -6.0 if int(r.get("f51_d4_lh_cnt", 0) or 0) >= 3 else 0.0,
        "f45_env_plate_3b": -6.0 if int(r.get("plate_3b_cnt", 0) or 0) >= 1 else 0.0,
        "f45_env_px_gt20": -6.0 if px_d4 > 20.0 else 0.0,
        "f45_env_mkt_nuke": -3.0 if int(r.get("d4_mkt_nuke_cnt", 0) or 0) >= 1 else 0.0,
        "f45_env_f47_reb": 6.0 if float(r.get("f47_reb_zt_r10", 0.0) or 0.0) >= 0.20 else 0.0,
        "f45_env_dow_mon": 6.0 if is_mon else 0.0,
        "f45_env_dow_thufri": -3.0 if ((not is_mon) and dow in (4, 5)) else 0.0,
        "f45_env_jan_may": -6.0 if mo in (1, 5) else 0.0,
    }
    return 100.0 + sum(atoms.values()), atoms


def build_4to5_exp_pool(d45: dict, s42: dict, ra_full: dict, p_trib: dict, sfc: pd.DataFrame) -> pd.DataFrame:
    """Build complete 4to5 pool (d45 + df45_full !gate_ok + m45 wide open/hr + TF wide open/hr) with V25 exits."""
    df_base = d45["df_all"].copy()
    m45 = pd.read_parquet(SIM / "backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
    m45["dt"] = m45["buy_date"].astype(str).str[:10]
    m45["c6"] = m45["code"].astype(str).str.zfill(6)
    m45_lu = {(r["dt"], r["c6"]): r for r in m45.to_dict("records")}

    # Fill NaN hr_pit/px_d4/lock_top10/real_free_mcap/mkt_max_board_prev on d45 hist rows from m45
    for idx, r in enumerate(df_base.itertuples(index=False)):
        mr = m45_lu.get((str(r.dt)[:10], str(r.c6).zfill(6)))
        if mr is not None:
            for dst, src in [("hr_pit", "tighter_headroom_pit"), ("px_d4", "px_d4"), ("lock_top10", "lock_top10"),
                             ("real_free_mcap", "real_free_mcap"), ("mkt_max_board_prev", "mkt_max_board_prev"),
                             ("open_board_count", "open_board_count")]:
                if pd.isna(df_base.at[idx, dst]):
                    df_base.at[idx, dst] = float(mr[src])
            df_base.at[idx, "prev_to"] = float(mr.get("prev_to", np.nan))
            df_base.at[idx, "prev_amt"] = float(mr.get("prev_amt", np.nan))
            df_base.at[idx, "core_gate"] = True
            df_base.at[idx, "in_base_pool"] = True
        else:
            df_base.at[idx, "core_gate"] = True
            df_base.at[idx, "in_base_pool"] = True

    have_keys = {(str(r.dt)[:10], str(r.c6).zfill(6)) for r in df_base.itertuples(index=False)}
    df45_full = p_trib["df45_full"].copy()
    df45_full["dt"] = df45_full["buy_date"].astype(str).str[:10]
    df45_full["c6"] = df45_full["c6"].astype(str).str.zfill(6)
    f45_lu = {(r["dt"], r["c6"]): r for r in df45_full.to_dict("records")}

    # Extra historical rows from m45 (open_pct in [-0.03, +0.098] & core_ok & sc_clean >= 98)
    cal_v22 = s42["pools"]["1to2"]["cal_5y_v22"]
    d2i_v22 = {d: i for i, d in enumerate(cal_v22)}
    ca = ra_full["c_assets_aug"]
    b5m = dict(ca["b5m"])
    cal_set = set(ca["cal_5y"])
    all_c = ca["cal_5y"]
    d2i_ca = {d: i for i, d in enumerate(all_c)}

    extra_cands = []
    need_5m = set()
    for r in m45.to_dict("records"):
        k = (r["dt"], r["c6"])
        if k in have_keys:
            continue
        buy_ok = bool(r.get("buyable_open") == True)
        tox_ok = not (bool(r.get("f_tox_90d", False)) or int(r.get("has_tox_notice", 0) or 0) > 0)
        reg_ok = not (bool(r.get("f_s_reg_10d", False)) or int(r.get("has_stock_reg", 0) or 0) > 0)
        bl_ok = not (bool(r.get("d4_blown_pm_5m", False)) or bool(r.get("d4_blown_pm_proxy", False)))
        if not (buy_ok and tox_ok and reg_ok and bl_ok):
            continue
        op = float(r.get("open_pct", 0.0))
        sc, atoms = _score_45_atoms_from_master(r, op)
        if sc < 0:
            continue
        sc_clean = sc - (atoms["f45_lhb_lh3"] + atoms["f45_left_obc_turn"] + 0.5 * atoms["f45_lhb_quant_sell"])
        if sc_clean < 98.0:
            continue
        extra_cands.append((k, r, sc, atoms))
        if k not in f45_lu:
            bi = d2i_ca.get(k[0], -1)
            if bi >= 0:
                for off in range(0, 17):
                    if bi + off < len(all_c):
                        need_5m.add((k[1], all_c[bi + off]))
    if need_5m:
        e12._load_extra_5m_into(b5m, need_5m, "2026-11-11")
    ca_sim = {**ca, "b5m": b5m}
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik]))
               for c6, dc in ca["daily_by_code"].items() for dk, ik in dc["d2i"].items()}

    ext_rows = []
    for (bd, c6), r, sc, atoms in extra_cands:
        if (bd, c6) in f45_lu:
            fr = f45_lu[(bd, c6)]
            p30 = json.loads(fr["mtm_030"]) if isinstance(fr["mtm_030"], str) else fr["mtm_030"]
            ed, ehh, r30, r80 = str(fr["exit_date"])[:10], int(fr["exit_hhmm"]), float(fr["net_ret_030"]), float(fr["net_ret_080"])
        else:
            dc = ca_sim["daily_by_code"].get(c6)
            if dc is None or bd not in dc["d2i"]:
                continue
            bpx = float(dc["open_raw"][dc["d2i"][bd]])
            row_in = {"buy_date": bd, "buy_hhmm": 925, "c6": c6, "code": c6, "name": str(r["name"]),
                      "score": float(sc), "open_pct": float(r["open_pct"]) * 100.0, "buy_price_val": bpx, "is_adj_px": False}
            s30 = ise.sim_trade_causal(row_in, "4to5", ca_sim, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True, use_1m_in_win=False)
            s80 = ise.sim_trade_causal(row_in, "4to5", ca_sim, {}, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=True, use_1m_in_win=False)
            ed, ehh, r30, r80 = str(s30["exit_date"])[:10], int(s30["exit_hhmm"]), float(s30["net_ret"]), float(s80["net_ret"])
            p30 = e12._build_mtm_030(c6, bd, ed, bpx, r30, adj_map, cal_v22, d2i_v22)
        ext_rows.append({
            "dt": bd, "exit_dt": ed, "buy_hhmm": 925, "exit_hhmm": ehh, "c6": c6, "name": str(r["name"]),
            "base_sc": float(sc), "open_pct": float(r["open_pct"]), "net_ret_030": r30, "net_ret_080": r80,
            "mtm_pairs_030": p30, "exit_at_open": bool(ehh == 925), "can_buy": True, "is_tf": False,
            "core_gate": True, "in_base_pool": False,
            "hr_pit": float(r.get("tighter_headroom_pit", np.nan)), "px_d4": float(r.get("px_d4", np.nan)),
            "lock_top10": float(r.get("lock_top10", np.nan)), "real_free_mcap": float(r.get("real_free_mcap", np.nan)),
            "mkt_max_board_prev": int(r.get("mkt_max_board_prev", 4) or 4), "open_board_count": int(r.get("open_board_count", 0) or 0),
            "prev_to": float(r.get("prev_to", np.nan)), "prev_amt": float(r.get("prev_amt", np.nan)),
            **atoms,
        })

    # Also add any TF 4to5 rows outside [2%, 7.5%] or hr_pit < 0.12 (all 22 TF cands in 4to5_premarket_cache.json)
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                         columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"])
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    tf_ext_cands, need_tf_c = [], set()
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        cands = json.loads((tmp / f"day_{sdt}" / "4to5_premarket_cache.json").read_text(encoding="utf-8")).get("candidates") or []
        if not cands:
            continue
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        q_items = []
        for c in cands:
            c6 = str(c["code"]).zfill(6)
            rq = q.get(c6, {})
            op_px = float(rq.get("open", 0.0) or 0.0)
            op_pct = float(rq.get("opct", -1.0)) if op_px > 0 else -1.0
            yz = bool(rq.get("is_yizi", False))
            q_items.append((c, c6, op_px, op_pct, yz))
        non_yz = [op_pct for _, _, op_px, op_pct, yz in q_items if (not yz) and op_px > 0 and op_pct < 0.098]
        b4_rival, top_op = len(non_yz), max(non_yz, default=-9.99)
        for c, c6, op_px, op_pct, yz in q_items:
            if (bdt, c6) in have_keys or yz or op_px <= 0 or op_pct >= 0.098:
                continue
            if bool(c.get("has_tox_strict", c.get("has_tox_notice", False))) or bool(c.get("has_stock_reg", False)) or bool(c.get("d4_blown_pm", False)):
                continue
            c_mod = dict(c)
            tight_px = float(c.get("tight_px", 99999.0))
            real_hr = (tight_px / op_px - 1.0) if op_px > 0 else 0.0
            c_mod["tight_px"] = max(tight_px, op_px * 1.125)  # bypass hr < 0.12 for scoring
            is_top1 = bool((not yz) and op_px > 0 and op_pct >= top_op - 1e-6)
            ev = f45.score_fixed_4to5_row(c_mod, open_px=op_px, open_pct=0.045, is_yizi_open=yz, is_top1_4b_open=is_top1, b4_rival_cnt=b4_rival, threshold=110)
            if float(ev["score"]) < 0:
                continue
            bd = ev["breakdown"]
            d4_op = _num(c.get("d4_open_pct"), 0.0)
            d4_buy = bool(c.get("d4_buyable_open", True))
            d3_yz = bool(c.get("d3_prev_is_yizi", False))
            px_d4 = _num(c.get("px_d4", c.get("close")), 0.0)
            atoms = {
                "f45_f49_chip": float(bd["f49_chip"]),
                "f45_f58_headroom": 6.0 if real_hr >= 0.25 else (4.0 if real_hr >= 0.22 else 0.0),
                "f45_status_lead": float(bd["status_lead"]),
                "f45_rival_open": float(bd["rival_open"]),
                "f45_left_v34_sole": 0.0, "f45_left_held_34": 0.0,
                "f45_left_yizi_sweet": 3.0 if (((d4_op > 0.092) or (not d4_buy) or d3_yz) and (0.020 <= op_pct <= 0.060)) else 0.0,
                "f45_left_obc_turn": 0.0,
                "f45_lhb_quant_sell": 0.0, "f45_lhb_inst_sell": 0.0, "f45_lhb_topyz_buy": 0.0, "f45_lhb_lh3": 0.0,
                "f45_env_plate_3b": 0.0, "f45_env_px_gt20": -6.0 if px_d4 > 20.0 else 0.0,
                "f45_env_mkt_nuke": 0.0, "f45_env_f47_reb": 0.0, "f45_env_dow_mon": 0.0, "f45_env_dow_thufri": 0.0, "f45_env_jan_may": 0.0,
            }
            sc_clean = float(ev["score"]) - float(bd["f58_headroom"]) + atoms["f45_f58_headroom"]
            if (((d4_op > 0.092) or (not d4_buy) or d3_yz) and not (0.020 <= op_pct <= 0.060)):
                sc_clean -= 3.0
            if sc_clean < 98.0:
                continue
            need_tf_c.add(c6)
            tf_ext_cands.append({
                "dt": bdt, "c6": c6, "name": str(c.get("name", c6)), "open_pct": op_pct, "buy_px": op_px,
                "base_sc": sc_clean, "is_tf": True, "can_buy": True, "core_gate": True, "in_base_pool": False,
                "hr_pit": real_hr, "px_d4": px_d4, "lock_top10": _num(c.get("lock_top10"), 38.0),
                "real_free_mcap": _num(c.get("real_free_mcap"), 25.0),
                "mkt_max_board_prev": int(_num(c.get("mkt_max_board_prev"), 4)),
                "open_board_count": int(_num(c.get("open_board_count"), 0)), **atoms,
            })
    if tf_ext_cands:
        csim = spl._build_tf_sim_context(p_trib, need_tf_c)
        cal_tf = set(p_trib["tf_data_full"]["cal_w"])
        for r in tf_ext_cands:
            s30, s80 = spl._sim_tf_one("4to5", r["dt"], r["c6"], r["name"], r["base_sc"], r["open_pct"] * 100.0, 925, r["buy_px"], 0.0, csim, cal_tf)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            r.update({"exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
                      "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30, "exit_at_open": False})

    out = pd.concat([df_base, pd.DataFrame(ext_rows), pd.DataFrame(tf_ext_cands)], ignore_index=True)
    print(f"[4to5_exp] total={len(out)} (base={len(df_base)}, ext_hist={len(ext_rows)}, ext_tf={len(tf_ext_cands)})", flush=True)
    return out
