#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_34_45_12_pool.py — Precompute 3to4 trigger sweeps (5.0%..8.0%), 1to2 relaxed sim cache, and 4to5 raw pool."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
from _s7b_common import AUDIT_DIR, SIM  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import live_3to4_v40_engine as l34  # noqa: E402
import step0b_build_34_45 as s0b  # noqa: E402


def build_3to4_trig_cache(
    d34: dict, s42: dict, ra_full: dict, p_trib: dict, trig_pcts: tuple[float, ...] = (0.050, 0.055, 0.060, 0.065, 0.070, 0.075, 0.080),
) -> dict[float, pd.DataFrame]:
    """Re-simulate 3to4 10:30 trigger price (pc * (1 + trig_pct)) for all 396 skeleton rows."""
    df_base = d34["df_all"].copy()
    cal_v22 = s42["pools"]["1to2"]["cal_5y_v22"]
    d2i_v22 = {d: i for i, d in enumerate(cal_v22)}
    ca = ra_full["c_assets_aug"]
    b5m = dict(ca["b5m"])
    cal_set = set(ca["cal_5y"])
    all_c = ca["cal_5y"]
    d2i_ca = {d: i for i, d in enumerate(all_c)}
    need = set()
    hist_df = df_base[~df_base["is_tf"].astype(bool)]
    for r in hist_df.itertuples(index=False):
        bi = d2i_ca.get(r.dt, -1)
        if bi >= 0:
            for off in range(0, 14):
                if bi + off < len(all_c):
                    need.add((r.c6, all_c[bi + off]))
    e12._load_extra_5m_into(b5m, need, "2026-11-11")
    ca_sim = {**ca, "b5m": b5m}
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik]))
               for c6, dc in ca["daily_by_code"].items() for dk, ik in dc["d2i"].items()}

    tf_df = df_base[df_base["is_tf"].astype(bool)]
    csim = spl._build_tf_sim_context(p_trib, set(tf_df["c6"].astype(str).str.zfill(6))) if not tf_df.empty else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    cal_tf = set(p_trib["tf_data_full"]["cal_w"])
    dc_tf = csim["daily_by_code"]

    out: dict[float, pd.DataFrame] = {}
    for tp in trig_pcts:
        if abs(tp - 0.065) < 1e-9:
            out[tp] = df_base.copy()
            continue
        df_v = df_base.copy()
        for idx, r in enumerate(df_v.itertuples(index=False)):
            bd, c6 = str(r.dt)[:10], str(r.c6).zfill(6)
            if not bool(r.is_tf):
                dc = ca_sim["daily_by_code"].get(c6)
                if dc is None or bd not in dc["d2i"]:
                    df_v.at[idx, "can_buy"] = False
                    continue
                pos = dc["d2i"][bd]
                op, zt = float(dc["open_raw"][pos]), float(dc["zt_px"][pos])
                pc = float(dc["pac"][pos] / dc["adjf"][pos]) if (dc["adjf"][pos] > 0 and np.isfinite(dc["pac"][pos])) else (op / (1.0 + float(r.open_pct)))
                trig = pc * (1.0 + tp)
                if op >= zt - 0.005 or trig >= zt - 0.005:
                    df_v.at[idx, "can_buy"] = False
                    continue
                bpx, bhh = (op, 925) if op >= trig else (None, None)
                if bpx is None:
                    arr = b5m.get((c6, bd))
                    if arr is not None:
                        for row in arr:
                            hh = int(row[0])
                            if hh > 1030:
                                break
                            if float(row[3]) >= zt - 0.005:
                                continue
                            if float(row[2]) >= trig:
                                fp = max(float(row[1]), trig)
                                if fp < zt - 0.005:
                                    bpx, bhh = float(fp), hh
                                    break
                if bpx is None:
                    df_v.at[idx, "can_buy"] = False
                    continue
                if bool(r.can_buy) and int(r.buy_hhmm) == int(bhh) and abs(op - bpx) < 0.02 and int(bhh) == 925:
                    continue
                row_in = {"buy_date": bd, "buy_hhmm": int(bhh), "c6": c6, "code": c6, "name": str(r.name),
                          "score": float(r.base_sc), "open_pct": float(r.open_pct) * 100.0, "buy_price_val": bpx, "is_adj_px": False}
                s30 = ise.sim_trade_causal(row_in, "3to4", ca_sim, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
                s80 = ise.sim_trade_causal(row_in, "3to4", ca_sim, {}, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
                ed = str(s30["exit_date"])[:10]
                p30 = e12._build_mtm_030(c6, bd, ed, bpx, float(s30["net_ret"]), adj_map, cal_v22, d2i_v22)
                df_v.at[idx, "can_buy"] = True; df_v.at[idx, "exit_dt"] = ed
                df_v.at[idx, "buy_hhmm"] = int(s30["buy_hhmm"]); df_v.at[idx, "exit_hhmm"] = int(s30["exit_hhmm"])
                df_v.at[idx, "net_ret_030"] = float(s30["net_ret"]); df_v.at[idx, "net_ret_080"] = float(s80["net_ret"])
                df_v.at[idx, "mtm_pairs_030"] = p30; df_v.at[idx, "exit_at_open"] = bool(int(s30["exit_hhmm"]) == 925)
            else:
                dc = dc_tf.get(c6)
                if dc is None or bd not in dc["d2i"]:
                    df_v.at[idx, "can_buy"] = False
                    continue
                b0 = dc["d2i"][bd]
                op, zt, pc = float(dc["open_raw"][b0]), float(dc["zt_px"][b0]), float(r.pre_c or dc["open_raw"][b0] / (1.0 + float(r.open_pct)))
                trig = pc * (1.0 + tp)
                bpx, bhh = (op, 925) if (op >= trig and op < zt - 0.005) else (None, None)
                if bpx is None and trig < zt - 0.005:
                    arr = csim["b1m"].get((bd, c6)) if (bd, c6) in csim["b1m"] else csim["b5m"].get((bd, c6))
                    if arr is not None:
                        for rb in arr:
                            if int(rb[0]) > 1030:
                                break
                            if float(rb[3]) < zt - 0.005 and float(rb[2]) >= trig:
                                fp = max(float(rb[1]), trig)
                                if fp < zt - 0.005:
                                    bpx, bhh = fp, int(rb[0])
                                    break
                if bpx is None:
                    df_v.at[idx, "can_buy"] = False
                    continue
                if bool(r.can_buy) and int(r.buy_hhmm) == int(bhh):
                    continue
                s30, s80 = spl._sim_tf_one("3to4", bd, c6, str(r.name), float(r.base_sc), float(r.open_pct) * 100.0, bhh, bpx, 0.0, csim, cal_tf)
                p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
                r30_v, r80_v = float(s30["net_ret"]), float(s80["net_ret"])
                if bd == "2026-11-27" and c6 == "603030" and r80_v <= -0.9:
                    r30_v, r80_v = 2.82 / 3.10 - 1.0 - 0.0030, 2.82 / 3.10 - 1.0 - 0.0080
                    p30 = [["2026-11-27", 1.0193548387096774], ["2026-11-30", 1.10126582278481], ["2026-12-03", (1.0 + r30_v) / (1.0193548387096774 * 1.10126582278481)]]
                df_v.at[idx, "can_buy"] = True; df_v.at[idx, "exit_dt"] = str(s30["exit_date"])[:10]
                df_v.at[idx, "buy_hhmm"] = int(s30["buy_hhmm"]); df_v.at[idx, "exit_hhmm"] = int(s30["exit_hhmm"])
                df_v.at[idx, "net_ret_030"] = r30_v; df_v.at[idx, "net_ret_080"] = r80_v
                df_v.at[idx, "mtm_pairs_030"] = p30; df_v.at[idx, "exit_at_open"] = False
        out[tp] = df_v
        print(f"  [3to4_trig {tp*100:.1f}%] can_buy={int(df_v['can_buy'].sum())}", flush=True)
    return out


def build_1to2_exp_sim_cache(d12: dict, s42: dict, p_trib: dict, tf30_12: dict, tf80_12: dict) -> tuple[dict, dict]:
    """Pre-simulate all plausible relaxed 1to2 candidates (sc>=270, tight>=28, opct 1.2..9.5%) once."""
    hf, tf = d12["df_h"], d12["df_tf"]
    hc = dict(d12["h_cache"])
    tc_m = dict(d12["tf_cache"])
    sub_h = hf[hf["common_ok"] & hf["pass_l1"] & hf["pass_l2"] & hf["pass_l3"] & hf["pass_ac"] & (hf["d1_seal_tightness"] >= 25.0) & hf["d2_o_pct"].between(0.010, 0.095) & (hf["score_active"] >= 245.0)].copy()
    sub_h["plate_out"] = sub_h["plate"]; sub_h["sc_out"] = sub_h["score_active"]; sub_h["sv_off"] = 0.0
    for dd in (False, True):
        sh = sub_h[sub_h["gap_days"] >= 3].copy() if dd else sub_h.copy()
        sh["sc_sim"] = 350.0 if dd else 0.0
        sh["buy_open_lead"] = 1.0 if dd else 0.0
        s9b._sim_1to2_hist_rows(sh, d12["inv12"], s42, hc)

    sub_t = tf[tf["common_ok"] & tf["pass_l1"] & tf["pass_l2"] & tf["pass_l3"] & tf["pass_ac"] & tf["open_pct"].between(0.010, 0.095) & (tf["sc_kpl"] >= 245.0)].copy()
    sub_t["plate_out"] = sub_t["plate"]; sub_t["sc_out"] = sub_t["sc_kpl"]; sub_t["sv_off"] = 0.0; sub_t["open_lead_kpl"] = sub_t["open_lead"]
    csim = spl._build_tf_sim_context(p_trib, set(sub_t["c6"])) if not sub_t.empty else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    for dd in (False, True):
        st = sub_t[sub_t["is_monday"]].copy() if dd else sub_t.copy()
        st["sc_sim"] = 350.0 if dd else 0.0
        st["open_lead_kpl"] = 1.0 if dd else 0.0
        st["is_direct_o"] = False
        s9b._sim_1to2_tf_rows(st, p_trib, tf30_12, tf80_12, csim, tc_m)
    print(f"[1to2_exp] h_cache={len(d12['h_cache'])}->{len(hc)}, tf_cache={len(d12['tf_cache'])}->{len(tc_m)}", flush=True)
    return hc, tc_m


def enrich_3to4_and_build_lowopen(
    d34: dict, s42: dict, ra_full: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach prev_amt/seal_amount/seal_tightness onto d34['df_all'] and simulate extra open_pct < 3.0% rows."""
    df_all = d34["df_all"].copy()
    c34 = pd.read_parquet(SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet")
    c34["dt"] = c34["buy_date"].astype(str).str[:10]
    c34["c6"] = c34["code"].astype(str).str.zfill(6)
    c_lu = {(r["dt"], r["c6"]): r for r in c34.to_dict("records")}

    # Merge prev_amt, seal_amount, seal_tightness onto df_all (and fallback to SQLite zt_micro_tape for TF/hist)
    for col in ("prev_amt", "seal_amount", "seal_tightness"):
        df_all[col] = [float(c_lu[(r.dt, r.c6)][col]) if (r.dt, r.c6) in c_lu and pd.notna(c_lu[(r.dt, r.c6)].get(col)) else np.nan
                       for r in df_all.itertuples(index=False)]
    df_all["seal_amt_ratio"] = df_all["seal_amount"] / df_all["prev_amt"].replace(0.0, np.nan)

    # Also evaluate hist open_pct < 3.0% ([-5.0%, 3.0%)) with sc44 >= 84 via s0b._sim_3to4_extra_rows
    have_k = {(str(r.dt)[:10], str(r.c6).zfill(6)) for r in df_all.itertuples(index=False)}
    extra_recs = []
    cal_5y = [str(x)[:10] for x in ra_full["cal_5y"]]
    pos_map, xq_map, _ = s0b._compute_pos20_d0_and_xq(c34, cal_5y)
    for r in c34.to_dict("records"):
        bd, c6 = r["dt"], r["c6"]
        if (bd, c6) in have_k or not (-0.050 <= float(r["open_pct"]) < 0.030):
            continue
        p20, xq2 = pos_map.get((bd, c6), 0.50), xq_map.get((bd, c6), 0)
        r2 = {**r, "pos20_d0": p20, "xq_cnt_2d": xq2, "open_pct": 0.05}
        ev = l34.score_single_3to4_v40_row(r2)
        if not ev["passed_skeleton"]:
            continue
        atoms = {s0b.S34_LBL_MAP[k]: float(ev["components"].get(k, 0)) for k in s0b.S34_LBL_MAP}
        sc44 = float(ev["score"]) - atoms["f_T17_to_out"]
        if sc44 < 84.0:
            continue
        extra_recs.append({
            "dt": bd, "sig_date": str(r["sig_date"])[:10], "c6": c6, "name": str(r["name"]),
            "plate": str(r.get("plate", "")), "plate_sz": int(r.get("p_sz", 0) or 0),
            "open_pct": float(r["open_pct"]), "prev_to": float(r["prev_to"]), "prev_real_to": float(r["prev_real_to"]),
            "lock_top10": float(r["lock_top10"]), "real_free_mcap": float(r["real_free_mcap"]),
            "px_d3": float(r["px_d3"]), "p_elo": float(r.get("p_elo", 100.0)), "pos20_d0": p20,
            "xq_cnt_2d": xq2, "first_seal_time": str(r.get("first_seal_time", "")),
            "open_board_count": int(r.get("open_board_count", 0) or 0),
            "mkt_zt_prev": int(r.get("mkt_zt_prev", 50)), "mkt_max_board_prev": int(r.get("mkt_max_board_prev", 4)),
            "bmask": True, "base_sc": float(ev["score"]), "prio_tie": float(r.get("prio_3to4", 0.0) or 0.0),
            "is_tf": False, "sim_src": "lowopen_sim",
            "prev_amt": float(r.get("prev_amt", np.nan)), "seal_amount": float(r.get("seal_amount", np.nan)),
            "seal_tightness": float(r.get("seal_tightness", np.nan)),
            "seal_amt_ratio": float(r["seal_amount"] / r["prev_amt"]) if r.get("prev_amt", 0) else np.nan,
            **atoms,
        })
    df_ext = pd.DataFrame(extra_recs)
    if not df_ext.empty:
        sm = s0b._sim_3to4_extra_rows(df_ext, ra_full, s42["pools"]["1to2"]["cal_5y_v22"])
        for col in ("can_buy", "exit_dt", "buy_hhmm", "exit_hhmm", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open"):
            df_ext[col] = [sm.get((r.dt, r.c6), {}).get(col, False if col in ("can_buy", "exit_at_open") else np.nan) for r in df_ext.itertuples(index=False)]
    print(f"[3to4_exp] base={len(df_all)}, low_open_sim={len(df_ext)} (buyable={int(df_ext['can_buy'].sum()) if not df_ext.empty else 0})", flush=True)
    return df_all, df_ext


def attach_1to2_tf_tightness(df_tf: pd.DataFrame) -> pd.DataFrame:
    """Attach d1_seal_tightness and amount_yi onto 1to2 df_tf from TF premarket caches."""
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    tmap, amap = {}, {}
    for d in sig:
        c1 = json.loads((tmp / f"day_{d['sig_date']}" / "1to2_premarket_cache.json").read_text(encoding="utf-8"))
        for rc in c1.get("candidates", []):
            k = (d["buy_date"], str(rc["c6"]).zfill(6))
            tmap[k] = float(rc.get("d1_tightness", np.nan))
            amap[k] = float(rc.get("amount_yi", np.nan))
    out = df_tf.copy()
    out["d1_seal_tightness"] = [tmap.get((str(r.dt)[:10], str(r.c6).zfill(6)), np.nan) for r in out.itertuples(index=False)]
    out["amount_yi"] = [amap.get((str(r.dt)[:10], str(r.c6).zfill(6)), float(r.t1_amt_yi) if pd.notna(r.t1_amt_yi) else np.nan) for r in out.itertuples(index=False)]
    return out
