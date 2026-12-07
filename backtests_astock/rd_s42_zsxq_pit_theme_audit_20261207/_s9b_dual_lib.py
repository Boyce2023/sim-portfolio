#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s9b_dual_lib.py — Dual-Table (KPL + ZSXQ PIT) cache builder & fusion evaluators for 4 10cm ladders."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

DIR = Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

from _s7b_common import (  # noqa: E402
    AUDIT_DIR, CUTOFF, EPOCHS, KPL_NEW, KPL_OLD, OUT_DIR, REBUILD_PKL,
    S42_BUNDLE_PKL, SIM, TRIB_PKL, load_daily_ashare, load_kpl_days, sim_single_slot_s42,
)
from _s7b_kpl_trackers import build_tracker_1to2_3to4, build_tracker_2to3, build_tracker_4to5  # noqa: E402
from _three_way_theme_lib import ThreeWayThemeEngine  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import _s7b_eval_3to4 as e34  # noqa: E402
import _s7b_eval_4to5 as e45  # noqa: E402
import _s8a_fast_eval as s8  # noqa: E402

S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
SCRIPTS_DIR = SIM / "scripts"
for _p in (S42_LAD_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s42_pool_lib as spl  # noqa: E402
import fast_1to2_today as f12  # noqa: E402
import fast_4to5_today as f45  # noqa: E402
import live_3to4_v40_engine as l34  # noqa: E402
import replay_helpers as rh  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402

CACHE_PKL = OUT_DIR / "_cache/step9b_dual_pool_cache.pkl"

S42_EXPECTED = {
    "1to2": (97, 411.8513),
    "2to3": (97, 434.5648),
    "3to4": (73, 888.6693),
    "4to5": (33, 25.6005),
}
S7B_NEW_EXPECTED = {
    "1to2": (106, 207.9704),
    "2to3": (104, 920.5765),
    "3to4": (73, 895.6398),
    "4to5": (34, 22.9076),
}


def _attach_post_roles(df: pd.DataFrame, dt_col: str, c6_col: str, eng: ThreeWayThemeEngine) -> pd.DataFrame:
    out = df.copy()
    out["z_role"] = "PRE"
    out["z_w1"] = 0.0
    out["z_w_hot"] = 0.0
    if out.empty:
        return out
    m_post = out[dt_col].astype(str).str[:10] >= CUTOFF
    if m_post.any():
        att = eng.attach(out.loc[m_post, [dt_col, c6_col]], dt_col, c6_col)
        out.loc[m_post, "z_role"] = att["z_role"].values
        out.loc[m_post, "z_w1"] = att["z_w1"].values
        out.loc[m_post, "z_w_hot"] = att["z_w_hot"].values
    return out


def _extract_1to2_hist_cols(hf: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "c6", "dt_str", "d2_dt", "name", "close", "plate", "r_short", "gap_days", "d2_o_pct",
        "trig_p", "buy_open_lead", "score_active", "sp_v", "thr_vec", "sv_v20",
        "common_ok", "open_in_win", "pass_l1", "pass_l2", "pass_l3", "pass_nd",
        "pass_ac", "d1_seal_tightness", "p_sz", "rk_theme", "is_pioneer_word",
        "has_new_term", "own_new_term", "notice_hard", "is_ma", "f_dd20_d0",
        "clean_brk60", "buyable_mkt_open_rk", "f_pos20_d0", "xq_pre_d2",
        "lhb_lh_cnt_d1", "surf_yz_d1", "sc_t3_pen", "pass_v20",
    ]
    return hf[cols].copy()


def _sim_1to2_hist_rows(sub_df: pd.DataFrame, inv: dict[str, Any], s42: dict[str, Any], sim_cache: dict[tuple[str, str, bool], dict | None]) -> pd.DataFrame:
    if sub_df.empty:
        return pd.DataFrame()
    cal_5y = s42["pools"]["1to2"]["cal_5y_v22"]
    s42_p12 = s42["pools"]["1to2"]["df_5y"]
    s42_set = {(str(r.dt), str(r.c6).zfill(6)) for r in s42_p12.itertuples(index=False)} if not s42_p12.empty else set()
    need_sim = {
        (str(r.d2_dt), str(r.c6).zfill(6), bool(r.gap_days >= 3 and r.sc_sim >= 310.0 and r.buy_open_lead >= 0.025))
        for r in sub_df.itertuples(index=False)
    }
    miss_keys = [k for k in need_sim if k not in sim_cache]
    if miss_keys:
        ctx_sim = {
            "all_dts": inv["all_dts"], "dt_to_idx": inv["dt_to_idx"], "price_lookup": inv["price_lookup"],
            "amt_lookup": inv["amt_lookup"], "tape_map": inv["tape_map"], "xq_by_c6": inv["xq_by_c6"],
            "bars_5m_map": dict(inv["bars_5m_map"]),
        }
        need_pairs = set()
        for d2, c6, _ in miss_keys:
            if (d2, c6) not in s42_set:
                idx2 = inv["dt_to_idx"].get(d2, -1)
                if idx2 >= 0:
                    for off in range(0, 6):
                        if idx2 + off < len(inv["all_dts"]):
                            need_pairs.add((c6, inv["all_dts"][idx2 + off]))
        e12._load_extra_5m_into(ctx_sim["bars_5m_map"], need_pairs, inv["end_dt"])
        sim_fn = e12.u12.make_trade_sim(ctx_sim, use_m1_d3_exempt=True)
        by_c, dmap, adj_map = inv["by_c"], inv["dmap"], inv["adj_close_map"]
        d2i = {d: i for i, d in enumerate(cal_5y)}
        row_lu = {(str(r.d2_dt), str(r.c6).zfill(6)): r for r in sub_df.itertuples(index=False)}
        for d2, c6, do_dir in miss_keys:
            r = row_lu[(d2, c6)]
            rd = r._asdict()
            rd["score_active"] = float(r.sc_sim)
            tr = sim_fn(rd)
            if tr is None:
                sim_cache[(d2, c6, do_dir)] = None
                continue
            e_dt, e_hhmm = str(tr["exit_date"]), int(tr["exit_hhmm"])
            b_px, e_px, e_open = float(tr["buy_price"]), float(tr["exit_price"]), bool(tr["exit_at_open"])
            eb = dmap.get((c6, e_dt))
            if eb is not None and e_hhmm >= 1455 and bool(eb.is_dt_exact):
                gc = by_c[c6]
                hits = gc.index[gc["dt_str"] == e_dt]
                if len(hits) > 0:
                    k = int(hits[0]) + 1
                    while k < len(gc) - 1 and bool(gc.loc[k, "is_yz_dt_exact"]):
                        k += 1
                    nb = gc.loc[k]
                    e_dt, e_hhmm, e_px, e_open = str(nb.dt_str), 925, round(float(nb.open), 2), True
            bb, eb2 = dmap.get((c6, d2)), dmap.get((c6, e_dt))
            adj_r = (float(eb2.adjf) / float(bb.adjf)) if (bb is not None and eb2 is not None and bb.adjf > 0) else 1.0
            r20 = round((e_px / b_px) * adj_r * (1.0 - 0.0020) - 1.0, 4)
            r30 = (1.0 + r20) / 0.9980 * 0.9970 - 1.0
            r80 = (1.0 + r20) / 0.9980 * 0.9920 - 1.0
            p30 = e12._build_mtm_030(c6, d2, e_dt, b_px, r30, adj_map, cal_5y, d2i)
            sim_cache[(d2, c6, do_dir)] = {
                "exit_dt": e_dt, "buy_hhmm": int(tr["buy_hhmm"]), "exit_hhmm": e_hhmm,
                "net_ret_030": float(r30), "net_ret_080": float(r80), "mtm_pairs_030": p30, "exit_at_open": e_open,
            }
    out = []
    for r in sub_df.itertuples(index=False):
        d2, c6 = str(r.d2_dt), str(r.c6).zfill(6)
        do_dir = bool(r.gap_days >= 3 and r.sc_sim >= 310.0 and r.buy_open_lead >= 0.025)
        sm = sim_cache.get((d2, c6, do_dir))
        if sm is None:
            continue
        out.append({
            "dt": d2, "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
            "c6": c6, "name": str(r.name), "plate": str(r.plate_out), "score": float(r.sc_out),
            "_sc_use": float(r.sc_out), "thr_eff": float(r.thr_vec),
            "net_ret_030": sm["net_ret_030"], "net_ret_080": sm["net_ret_080"], "mtm_pairs_030": sm["mtm_pairs_030"],
            "sort_key_extra": (float(r.sv_off), 0.0), "open_pct": float(r.d2_o_pct),
            "exit_at_open": sm["exit_at_open"], "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    return pd.DataFrame(out)


def _build_1to2_tf_table(tr12_o: dict[str, Any], tr12_n: dict[str, Any], eng: ThreeWayThemeEngine) -> pd.DataFrame:
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    all_codes = {
        str(c["c6"]).zfill(6)
        for d in sig
        for c in json.loads((tmp / f"day_{d['sig_date']}" / "1to2_premarket_cache.json").read_text(encoding="utf-8")).get("candidates", [])
    }
    ntf_map = e12._load_tf_notice_flags(all_codes, "2026-12-03")
    rows = []
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c1_raw = json.loads((tmp / f"day_{sdt}" / "1to2_premarket_cache.json").read_text(encoding="utf-8"))
        c1_o = e12._retag_1to2_tf_cache(c1_raw, tr12_o, ntf_map)
        c1_n = e12._retag_1to2_tf_cache(c1_raw, tr12_n, ntf_map)
        thr1 = float(c1_o.get("mkt_sentiment", {}).get("tot_thr", 304.8))
        df_o, m_o = f12.evaluate_1to2_v19_df(c1_o, q, mock_map={})
        df_n, m_n = f12.evaluate_1to2_v19_df(c1_n, q, mock_map={})
        if df_o.empty:
            continue
        assert list(df_o["c6"]) == list(df_n["c6"]), f"1to2 TF mismatch {bdt}"
        c_ok = (~bool(m_o["nuclear_halt"])) and (~bool(m_o["promo_freeze"]))
        for ro, rn in zip(df_o.to_dict("records"), df_n.to_dict("records")):
            rows.append({
                "dt": bdt, "sig_date": sdt, "c6": str(ro["c6"]).zfill(6), "name": str(ro.get("name", ro["c6"])),
                "plate_kpl": str(ro.get("plate", "")), "plate_zsxq": str(rn.get("plate", "")),
                "sc_kpl": float(ro["tot_v18"]), "sp_kpl": float(ro["s_prior_wk"]), "sv_kpl": float(ro["rank_sv"]),
                "sc_zsxq": float(rn["tot_v18"]), "sp_zsxq": float(rn["s_prior_wk"]), "sv_zsxq": float(rn["rank_sv"]),
                "thr_vec": thr1,
                "pass_kpl": bool(ro["passed_base"]) and (float(ro["tot_v18"]) >= thr1),
                "pass_zsxq": bool(rn["passed_base"]) and (float(rn["tot_v18"]) >= thr1),
                "common_ok_kpl": bool(ro["is_buyable_open"]) and c_ok,
                "o_ok": bool(ro["o_ok"]), "purifier_ok_kpl": bool(ro["purifier_ok"]),
                "pass_l3_kpl": bool(ro["pass_l3"]), "pass_nd_kpl": bool(ro["pass_nd"]),
                "passed_v18_kpl": bool(ro["passed_v18"]), "fb_dom295_kpl": bool(ro["fb_dom295"]),
                "rk_theme_kpl": int(ro.get("rk_theme", 99)),
                "is_monday": bool(m_o["is_monday"]), "open_pct": float(ro["o_pct"]),
                "trig_p": float(ro["trig_p"]), "open_lead_kpl": float(ro["open_lead"]), "open_lead_zsxq": float(rn["open_lead"]),
                "is_direct_o": bool(ro["is_direct_open"]), "is_direct_n": bool(rn["is_direct_open"]),
                "xq_pre": float(ro.get("xq_cnt_pre", 0.0) or 0.0),
            })
    df_tf = pd.DataFrame(rows)
    return eng.attach(df_tf, "dt", "c6") if not df_tf.empty else df_tf


def _sim_1to2_tf_rows(sub_tf: pd.DataFrame, p_trib: dict[str, Any], tf30_12: dict, tf80_12: dict, cache_sim: dict, sim_tf_cache: dict) -> pd.DataFrame:
    if sub_tf.empty:
        return pd.DataFrame()
    cal_set = set(p_trib["tf_data_full"]["cal_w"])
    dc_map = cache_sim["daily_by_code"]
    out = []
    for r in sub_tf.itertuples(index=False):
        key = (r.dt, r.c6)
        do_dir = bool(r.is_monday and (r.sc_sim >= 310.0) and (r.open_lead_kpl >= 0.025))
        if key in tf30_12 and do_dir == bool(r.is_direct_o):
            t3 = tf30_12[key]
            if bool(t3.get("is_untrig", False)):
                continue
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80_12.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
            ed, bh, eh = str(t3["exit_date"])[:10], int(t3["buy_hhmm"]), int(t3["exit_hhmm"])
        else:
            ck = (r.dt, r.c6, do_dir)
            if ck not in sim_tf_cache:
                dc = dc_map.get(r.c6)
                if dc is None or r.dt not in dc["d2i"]:
                    sim_tf_cache[ck] = None
                else:
                    b0 = dc["d2i"][r.dt]
                    bh0, bpx0, untr = 925, float(dc["open_raw"][b0]), False
                    if not do_dir:
                        arr_b = cache_sim["b1m"].get(key) if key in cache_sim["b1m"] else cache_sim["b5m"].get(key)
                        filled = False
                        if arr_b is not None:
                            for rb in arr_b:
                                if int(rb[0]) > 1130:
                                    break
                                if float(rb[2]) >= r.trig_p - 1e-4:
                                    bh0, bpx0, filled = int(rb[0]), min(float(dc["zt_px"][b0]), max(float(rb[1]), r.trig_p)), True
                                    break
                        if not filled:
                            untr = True
                    if untr:
                        sim_tf_cache[ck] = None
                    else:
                        s30, s80 = spl._sim_tf_one("1to2", r.dt, r.c6, r.name, float(r.sc_out), r.open_pct * 100.0, bh0, bpx0, r.xq_pre, cache_sim, cal_set)
                        p30_s = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
                        sim_tf_cache[ck] = {
                            "exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
                            "r30": float(s30["net_ret"]), "r80": float(s80["net_ret"]), "p30": p30_s,
                        }
            sm = sim_tf_cache[ck]
            if sm is None:
                continue
            ed, bh, eh, r30, r80, p30 = sm["exit_dt"], sm["buy_hhmm"], sm["exit_hhmm"], sm["r30"], sm["r80"], sm["p30"]
        out.append({
            "dt": r.dt, "exit_dt": ed, "buy_hhmm": bh, "exit_hhmm": eh, "c6": r.c6, "name": r.name,
            "plate": r.plate_out, "score": float(r.sc_out), "_sc_use": float(r.sc_out), "thr_eff": float(r.thr_vec),
            "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30,
            "sort_key_extra": (float(r.sv_off), 0.0), "open_pct": r.open_pct,
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    return pd.DataFrame(out)


def _attach_1to2_extra_flags(hf: pd.DataFrame) -> pd.DataFrame:
    wk = (hf["gap_days"] >= 3).to_numpy()
    p_tight = (hf["d1_seal_tightness"] >= 37.0).to_numpy()
    c_ok = hf["common_ok"].to_numpy()
    o_win = hf["open_in_win"].to_numpy()
    l1, l2, l3, nd, ac = hf["pass_l1"].to_numpy(), hf["pass_l2"].to_numpy(), hf["pass_l3"].to_numpy(), hf["pass_nd"].to_numpy(), hf["pass_ac"].to_numpy()
    tbrk = hf["true_buy_rk"].to_numpy()
    m_t2 = (c_ok & (hf["p_sz"] == 1).to_numpy() & (hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"] | hf["notice_hard"] | hf["is_ma"]).to_numpy()
            & hf["d2_o_pct"].between(0.035, 0.078).to_numpy() & (hf["buyable_mkt_open_rk"] <= 3).to_numpy()
            & (hf["d1_seal_tightness"] >= 15.0).to_numpy() & ((hf["f_dd20_d0"] <= 0.88) | (hf["clean_brk60"] == 1)).to_numpy() & l2 & p_tight)
    cat_ok = (hf["notice_hard"] | hf["is_ma"] | hf["is_pioneer_word"] | hf["has_new_term"] | hf["own_new_term"]).to_numpy()
    fb_dom = (c_ok & o_win & l1 & l2 & l3 & nd & ac & p_tight
              & np.isin(hf["rk_theme"].fillna(99).to_numpy(), [2, 3]) & (tbrk == 1) & (hf["xq_pre_d2"].to_numpy() < 4)
              & (hf["f_pos20_d0"].fillna(0.5).to_numpy() <= 0.40) & cat_ok & (hf["lhb_lh_cnt_d1"].to_numpy() == 0)
              & (hf["surf_yz_d1"].to_numpy() != 1) & ((hf["score_active"].to_numpy() - hf["sc_t3_pen"].to_numpy()) >= 295.0))
    m_t1 = c_ok & o_win & (hf["sp_v"].to_numpy() >= 45.0) & (hf["score_active"].to_numpy() >= hf["thr_vec"].to_numpy()) & l1 & l2 & l3 & nd & ac & p_tight
    mmon = c_ok & wk & hf["d2_o_pct"].between(0.015, 0.090).to_numpy() & (hf["sp_v"].to_numpy() >= 38.0) & (hf["score_active"].to_numpy() >= hf["thr_vec"].to_numpy()) & l1 & l2 & l3 & nd & ac & p_tight
    tot_v19 = m_t1 | m_t2 | mmon | fb_dom
    hf["m_t2_flag"] = m_t2
    hf["fb_dom_flag"] = fb_dom
    hf["pur_all_flag"] = c_ok & o_win & l1 & l2 & l3 & nd & ac & p_tight
    hf["mon_all_flag"] = c_ok & wk & hf["d2_o_pct"].between(0.015, 0.090).to_numpy() & l1 & l2 & l3 & nd & ac & p_tight
    hf["struct_blk_flag"] = tot_v19 & (~hf["pass_v20"].to_numpy())
    return hf


def _build_1to2_dual_data(s42: dict[str, Any], df_d18: pd.DataFrame, eng: ThreeWayThemeEngine) -> dict[str, Any]:
    inv12 = e12.prepare_1to2_invariant("2026-11-11", "2026-11-16")
    df_u12 = e12.u12.load_full_prices_pit("2026-12-03")[0]
    tr12_o = build_tracker_1to2_3to4(KPL_OLD, df_u12, "2026-12-03", include_empty_holidays=True)
    tr12_n = build_tracker_1to2_3to4(KPL_NEW, df_u12, "2026-12-03", include_empty_holidays=True)
    hf_o = e12._score_hist_v20(e12._attach_invariant_hist(e12._build_hist_fb_table(inv12, tr12_o), inv12), tr12_o, inv12["fb20_dates"])
    hf_n = e12._score_hist_v20(e12._attach_invariant_hist(e12._build_hist_fb_table(inv12, tr12_n), inv12), tr12_n, inv12["fb20_dates"])
    hf_o, hf_n = _attach_1to2_extra_flags(hf_o), _attach_1to2_extra_flags(hf_n)
    m5y = (hf_o["d2_dt"] >= "2021-11-15") & (hf_o["d2_dt"] <= "2026-11-11")
    ho, hn = hf_o[m5y].copy().reset_index(drop=True), hf_n[m5y].copy().reset_index(drop=True)
    assert (ho["c6"] == hn["c6"]).all() and (ho["d2_dt"] == hn["d2_dt"]).all(), "1to2 hist alignment fail"
    keep_cols = [
        "c6", "dt_str", "d2_dt", "name", "close", "gap_days", "d2_o_pct", "trig_p", "buy_open_lead",
        "thr_vec", "common_ok", "pur_all_flag", "mon_all_flag",
    ]
    df_h = ho[keep_cols].copy()
    df_h["plate_kpl"], df_h["plate_zsxq"] = ho["plate"].values, hn["plate"].values
    df_h["buy_open_lead_kpl"], df_h["buy_open_lead_zsxq"] = ho["buy_open_lead"].to_numpy(float), hn["buy_open_lead"].to_numpy(float)
    df_h["sc_kpl"], df_h["sp_kpl"], df_h["sv_kpl"] = ho["score_active"].to_numpy(float), ho["sp_v"].to_numpy(float), ho["sv_v20"].to_numpy(float)
    df_h["sc_zsxq"], df_h["sp_zsxq"], df_h["sv_zsxq"] = hn["score_active"].to_numpy(float), hn["sp_v"].to_numpy(float), hn["sv_v20"].to_numpy(float)
    df_h["pass_kpl"], df_h["pass_zsxq"] = ho["pass_v20"].to_numpy(bool), hn["pass_v20"].to_numpy(bool)
    df_h["m_t2_kpl"], df_h["fb_dom_kpl"], df_h["struct_blk_kpl"] = ho["m_t2_flag"].to_numpy(bool), ho["fb_dom_flag"].to_numpy(bool), ho["struct_blk_flag"].to_numpy(bool)
    df_h["m_t2_zsxq"], df_h["fb_dom_zsxq"], df_h["struct_blk_zsxq"] = hn["m_t2_flag"].to_numpy(bool), hn["fb_dom_flag"].to_numpy(bool), hn["struct_blk_flag"].to_numpy(bool)
    df_h["rk_theme_kpl"], df_h["rk_theme_zsxq"] = ho["rk_theme"].fillna(99).to_numpy(float), hn["rk_theme"].fillna(99).to_numpy(float)
    # Attach ZSXQ role only on post-cutoff (and keep empty on pre-cutoff for speed)
    m_post = df_h["d2_dt"] >= CUTOFF
    df_h["z_role"] = "PRE"
    df_h["z_w1"] = 0.0
    df_h["z_w_hot"] = 0.0
    if m_post.any():
        att = eng.attach(df_h.loc[m_post, ["d2_dt", "c6"]], "d2_dt", "c6")
        df_h.loc[m_post, "z_role"] = att["z_role"].values
        df_h.loc[m_post, "z_w1"] = att["z_w1"].values
        df_h.loc[m_post, "z_w_hot"] = att["z_w_hot"].values
    df_tf = _build_1to2_tf_table(tr12_o, tr12_n, eng)
    return {"inv12": inv12, "df_h": df_h, "df_tf": df_tf}


def _presim_1to2(df_h: pd.DataFrame, df_tf: pd.DataFrame, inv12: dict, s42: dict, p_trib: dict, tf_030: dict, tf_080: dict) -> tuple[dict, dict]:
    h_cache: dict[tuple[str, str, bool], dict | None] = {}
    m_cand = df_h["pass_kpl"] | df_h["pass_zsxq"] | ((df_h["pur_all_flag"] | df_h["mon_all_flag"]) & (np.maximum(df_h["sc_kpl"], df_h["sc_zsxq"]) >= 240.0))
    sub = df_h[m_cand].copy()
    sub["plate_out"] = sub["plate_kpl"]
    sub["sc_out"] = sub["sc_kpl"]
    sub["sv_off"] = 0.0
    for dd in (False, True):
        if dd:
            sub_dd = sub[sub["gap_days"] >= 3].copy()
            sub_dd["sc_sim"] = 350.0
            sub_dd["buy_open_lead"] = 1.0
        else:
            sub_dd = sub.copy()
            sub_dd["sc_sim"] = 0.0
            sub_dd["buy_open_lead"] = 0.0
        _sim_1to2_hist_rows(sub_dd, inv12, s42, h_cache)

    tf_cache: dict[tuple[str, str, bool], dict | None] = {}
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("1to2", [])}
    m_tf = df_tf["pass_kpl"] | df_tf["pass_zsxq"] | (df_tf["common_ok_kpl"] & (np.maximum(df_tf["sc_kpl"], df_tf["sc_zsxq"]) >= 240.0))
    sub_t = df_tf[m_tf].copy()
    need_c = set(sub_t["c6"].tolist())
    csim = spl._build_tf_sim_context(p_trib, need_c) if need_c else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    sub_t["plate_out"], sub_t["sc_out"], sub_t["sv_off"] = sub_t["plate_kpl"], sub_t["sc_kpl"], 0.0
    for dd in (False, True):
        st2 = sub_t[sub_t["is_monday"]].copy() if dd else sub_t.copy()
        st2["sc_sim"] = 350.0 if dd else 0.0
        st2["open_lead_kpl"] = 1.0 if dd else 0.0
        st2["is_direct_o"] = False
        _sim_1to2_tf_rows(st2, p_trib, tf30_12, tf80_12, csim, tf_cache)
    return h_cache, tf_cache


def _build_2to3_dual_data(s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame, tf_030: dict, tf_080: dict, eng: ThreeWayThemeEngine) -> dict[str, Any]:
    ctx = s8.build_2to3_context()
    kpl_old_all = load_kpl_days(KPL_OLD, "2026-12-03")
    kpl_new_all = load_kpl_days(KPL_NEW, "2026-12-03")
    snap = s8.prepare_tracker_pre_snap(kpl_old_all, df_d18, set(kpl_old_all.keys()) | set(kpl_new_all.keys()))
    tr_old = s8.resume_tracker_post(snap, kpl_old_all, "2026-12-03")
    tr_new = s8.resume_tracker_post(snap, kpl_new_all, "2026-12-03")
    old_h, old_t = s8._compute_plate_terms_hist(ctx["pref"], tr_old), s8._compute_plate_terms_tf(ctx["tf_cands"], tr_old)
    new_h, new_t = s8._compute_plate_terms_hist(ctx["pref"], tr_new), s8._compute_plate_terms_tf(ctx["tf_cands"], tr_new)
    s8.finalize_ctx_bases(ctx, old_h)
    # Pre-simulate all rows that could pass ANY dual combination (sc >= 75, bmask, min_psz < 15)
    sc_o = ctx["hist_base_o"] + ctx["hist_ml_d"]
    sc_n = sc_o - old_h["ppts"] + new_h["ppts"]
    sc_opt = sc_o - old_h["ppts"] + np.maximum(old_h["ppts"], new_h["ppts"])
    m_pre = ctx["hist_bmask"] & (np.minimum(old_h["psz"], new_h["psz"]) < 15) & (np.maximum.reduce([sc_o, sc_n, sc_opt]) >= 75.0)
    s8._ensure_hist_sims(ctx, m_pre, sc_n)
    tf_idxs = [i for i, x in enumerate(ctx["tf_cands"]) if x["nonpsz_ok"] and min(int(old_t["psz"][i]), int(new_t["psz"][i])) < 15]
    s8._ensure_tf_sims(ctx, tf_idxs, [x["raw_sc"] for x in ctx["tf_cands"]])

    # Attach ZSXQ ThreeWayThemeEngine roles (strictly >= CUTOFF)
    df_ph = _attach_post_roles(ctx["pref"][["buy_date", "code"]].copy(), "buy_date", "code", eng)
    df_pt = _attach_post_roles(pd.DataFrame([{"dt": x["dt"], "c6": x["c6"]} for x in ctx["tf_cands"]]), "dt", "c6", eng)
    return {
        "pref_meta": ctx["pref"][["buy_date", "sig_date", "d1_date", "code", "name", "open_pct", "plate_sz"]].copy(),
        "hist_lu": {k: (v if isinstance(v, dict) else v._asdict()) for k, v in ctx["hist_lu"].items()},
        "hist_base_o": ctx["hist_base_o"], "hist_ml_d": ctx["hist_ml_d"], "hist_bmask": ctx["hist_bmask"],
        "hist_sim_cache": ctx["hist_sim_cache"], "old_h": old_h, "new_h": new_h, "z_role_h": df_ph["z_role"].to_numpy(),
        "tf_cands": ctx["tf_cands"], "tf30_23": ctx["tf30_23"], "tf80_23": ctx["tf80_23"],
        "tf_sim_cache": ctx["tf_sim_cache"], "old_t": old_t, "new_t": new_t, "z_role_t": df_pt["z_role"].to_numpy(),
    }


def _eval_3to4_exit_by_mode(
    rec: dict[str, Any], ca: dict[str, Any], cal_set: set[str], cal_v22: list[str],
    d2i_v22: dict[str, int], adj_map: dict, tr_eo: dict, tr_en: dict, mode: str,
) -> dict[str, Any] | None:
    if mode == "kpl":
        return None
    bd, c6 = str(rec["buy_date"])[:10], str(rec["code"]).zfill(6)
    dc = ca["daily_by_code"].get(c6)
    kmap = ca["states_3to4"].get((bd, c6))
    if not dc or not kmap or bd not in dc["d2i"]:
        return None
    b0 = dc["d2i"][bd]
    sig_dt = dc["dates"][b0 - 1]
    lo = float(tr_eo.get((sig_dt, c6), {}).get("p_elo", 100.0))
    ln = float(tr_en.get((sig_dt, c6), {}).get("p_elo", 100.0))
    new_kmap, any_ge1 = {}, False
    for hdt in sorted(kmap.keys()):
        ki = dc["d2i"].get(hdt)
        if ki is None:
            continue
        dp = dc["dates"][ki - 1]
        if (dp, c6) in tr_eo:
            lo = float(tr_eo[(dp, c6)]["p_elo"])
        if (dp, c6) in tr_en:
            ln = float(tr_en[(dp, c6)]["p_elo"])
        ev = ln if mode == "zsxq" else (max(lo, ln) if mode == "max" else (min(lo, ln) if mode == "min" else 0.5 * (lo + ln)))
        xo, xn = (lo >= 135.0), (ev >= 135.0)
        d_cur = dict(kmap[hdt])
        r7_new = int(d_cur["risk7"]) - int(xo) + int(xn)
        if (int(d_cur["risk7"]) >= 1) != (r7_new >= 1):
            any_ge1 = True
        d_cur["xf21_135"], d_cur["risk7"] = xn, r7_new
        new_kmap[hdt] = d_cur
    if not any_ge1:
        return None
    r_in = {**rec, "c6": c6, "score": float(rec["orig_score"])}
    so30 = e34.ise.sim_trade_causal(r_in, "3to4", ca, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
    ca_n = {**ca, "states_3to4": {**ca["states_3to4"], (bd, c6): new_kmap}}
    sn30 = e34.ise.sim_trade_causal(r_in, "3to4", ca_n, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
    if (str(sn30["exit_date"])[:10], int(sn30["exit_hhmm"]), sn30["exit_reason"]) == (str(so30["exit_date"])[:10], int(so30["exit_hhmm"]), so30["exit_reason"]) and abs(float(sn30["net_ret"]) - float(so30["net_ret"])) < 1e-6:
        return None
    sn80 = e34.ise.sim_trade_causal(r_in, "3to4", ca_n, {}, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
    bpx = float(rec.get("buy_price", 0.0) or 0.0) or float(dc["close_raw"][b0])
    p30 = e12._build_mtm_030(c6, bd, str(sn30["exit_date"])[:10], bpx, float(sn30["net_ret"]), adj_map, cal_v22, d2i_v22)
    return {
        "exit_dt": str(sn30["exit_date"])[:10], "exit_hhmm": int(sn30["exit_hhmm"]),
        "net_ret_030": float(sn30["net_ret"]), "net_ret_080": float(sn80["net_ret"]),
        "mtm_pairs_030": p30, "exit_at_open": bool(sn30["exit_hhmm"] == 925),
    }


def _build_3to4_dual_data(s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame, tf_030: dict, tf_080: dict, eng: ThreeWayThemeEngine) -> dict[str, Any]:
    df_ex = e34._load_3to4_exit_daily("2026-12-03")
    tr_eo = build_tracker_1to2_3to4(KPL_OLD, df_ex, "2026-12-03", include_empty_holidays=True)["stock_theme_5y"]
    tr_en = build_tracker_1to2_3to4(KPL_NEW, df_ex, "2026-12-03", include_empty_holidays=True)["stock_theme_5y"]
    tr34_o = build_tracker_1to2_3to4(KPL_OLD, df_d18, "2026-12-03", include_empty_holidays=True)
    tr34_n = build_tracker_1to2_3to4(KPL_NEW, df_d18, "2026-12-03", include_empty_holidays=True)
    st_o, st_n = tr34_o["stock_theme_5y"], tr34_n["stock_theme_5y"]
    fb_o, fb_n, pop_o, pop_n = e34._build_3to4_buyside_maps(df_d18, st_o, st_n, "2026-11-11")

    ca = ra_full["c_assets_aug"]
    pe34 = ra_full["c_v22"]["pools_ext"]["3to4"].copy().reset_index(drop=True)
    vc34 = ra_full["c_v22"]["other5_variants"]["3to4"]["m4_4way_bl15"]
    pe34["bmask"] = np.asarray(vc34["mask"], dtype=bool) if vc34["mask"] is not None else True
    pe34["dt"], pe34["c6"] = pe34["buy_date"].astype(str).str[:10], pe34["code"].astype(str).str.zfill(6)
    pe34 = pe34[(pe34["dt"] <= "2026-11-11") & pe34["can_buy_hygiene"].astype(bool) & pe34["bmask"].astype(bool)].copy().reset_index(drop=True)
    cal_v22 = s42["pools"]["1to2"]["cal_5y_v22"]
    d2i_v22, cal_set = {d: i for i, d in enumerate(cal_v22)}, set(ca["cal_5y"])
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik])) for c6, dc in ca["daily_by_code"].items() for dk, ik in dc["d2i"].items()}
    s42_lu = {(str(r.dt), str(r.c6).zfill(6)): r for r in s42["pools"]["3to4"]["df_all"].itertuples(index=False)}

    hist_rows = []
    for rec in pe34.to_dict("records"):
        bd, c6, osc = rec["dt"], rec["c6"], float(rec["orig_score"])
        dc = ca["daily_by_code"].get(c6)
        if not dc or bd not in dc["d2i"] or (bd, c6) not in s42_lu:
            continue
        sd = dc["dates"][dc["d2i"][bd] - 1]
        to, tn = st_o.get((sd, c6), {"plate": "其他", "p_elo": 100.0}), st_n.get((sd, c6), {"plate": "其他", "p_elo": 100.0})
        ho_o, yz_o = fb_o.get((sd, to["plate"]), (0, 0))
        ho_n, yz_n = fb_n.get((sd, tn["plate"]), (0, 0))
        po_o, po_n = pop_o.get((bd, to["plate"]), 0.0), pop_n.get((bd, tn["plate"]), 0.0)
        pts_o = (3.0 if to["p_elo"] >= 115 else 0.0) + (4.0 if (ho_o >= 2 and yz_o == 0) else 0.0) + (-7.0 if yz_o >= 1 else 0.0) + (-10.0 if po_o < -0.015 else 0.0)
        pts_n = (3.0 if tn["p_elo"] >= 115 else 0.0) + (4.0 if (ho_n >= 2 and yz_n == 0) else 0.0) + (-7.0 if yz_n >= 1 else 0.0) + (-10.0 if po_n < -0.015 else 0.0)
        sr = s42_lu[(bd, c6)]
        ex_modes = {m: _eval_3to4_exit_by_mode(rec, ca, cal_set, cal_v22, d2i_v22, adj_map, tr_eo, tr_en, m) for m in ("zsxq", "max", "min", "avg")} if bd >= CUTOFF else {}
        hist_rows.append({
            "dt": bd, "c6": c6, "name": str(sr.name), "plate_kpl": to["plate"], "plate_zsxq": tn["plate"],
            "p_elo_kpl": float(to["p_elo"]), "p_elo_zsxq": float(tn["p_elo"]),
            "pts_kpl": pts_o, "pts_zsxq": pts_n, "sc_kpl": osc, "sc_zsxq": osc - pts_o + pts_n,
            "base_sc_no_plate": osc - pts_o, "fb_ho_kpl": ho_o, "fb_yz_kpl": yz_o, "pop_kpl": po_o,
            "fb_ho_zsxq": ho_n, "fb_yz_zsxq": yz_n, "pop_zsxq": po_n,
            "exit_dt": sr.exit_dt, "buy_hhmm": int(sr.buy_hhmm), "exit_hhmm": int(sr.exit_hhmm),
            "net_ret_030": float(sr.net_ret_030), "net_ret_080": float(sr.net_ret_080),
            "mtm_pairs_030": sr.mtm_pairs_030, "open_pct": float(sr.open_pct),
            "exit_at_open": bool(sr.exit_at_open), "prio_tie": float(rec.get("prio_tie", 0.0) or 0.0),
            "ex_modes": ex_modes,
        })
    df_h = _attach_post_roles(pd.DataFrame(hist_rows), "dt", "c6", eng)
    df_tf = _build_3to4_tf_dual(tr34_o, tr34_n, df_d18, p_trib, tf_030, tf_080, eng)
    return {"df_h": df_h, "df_tf": df_tf}


def _build_3to4_tf_dual(tr_o: dict, tr_n: dict, df_d18: pd.DataFrame, p_trib: dict, tf_030: dict, tf_080: dict, eng: ThreeWayThemeEngine) -> pd.DataFrame:
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    st_o, st_n = tr_o["stock_theme_5y"], tr_n["stock_theme_5y"]
    ps_o, ps_n = tr_o["plate_stocks_day"], tr_n["plate_stocks_day"]
    fb_set = {(r.dt_str, r.c6) for r in df_d18[(df_d18["dt_str"] >= "2026-11-01") & df_d18["is_first_board"]][["dt_str", "c6"]].itertuples(index=False)}
    rows = []
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        obj = json.loads((tmp / f"day_{sdt}" / "3to4_premarket_cache.json").read_text(encoding="utf-8"))
        env, cands = obj["env"], obj.get("candidates", [])
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        ops = [float(q.get(str(c["code"]).zfill(6), {}).get("opct", -1.0)) for c in cands if not c.get("prev_is_yizi") and not bool(q.get(str(c["code"]).zfill(6), {}).get("is_yizi"))]
        top_op = max(ops, default=-9.0)
        for c in cands:
            c6 = str(c["code"]).zfill(6)
            rq = q.get(c6, {})
            opn = float(rq.get("open", 0.0) or 0.0)
            op = float(rq.get("opct", -1.0)) if opn > 0 else -1.0
            yz = bool(rq.get("is_yizi", False))
            res_side = {}
            for tag, is_new, st_m, ps_m in [("kpl", False, st_o, ps_o), ("zsxq", True, st_n, ps_n)]:
                ti = st_m.get((sdt, c6), {"plate": "其他", "p_elo": 100.0})
                c2 = {**c, **env, "open_pct": op, "buyable_open": bool(opn > 0 and not yz), "is_top1_3b_open": (not yz) and (op >= top_op - 1e-6)}
                if is_new or c.get("p_elo") is None:
                    pl = ti["plate"]
                    peers = [pc for pc in ps_m.get((sdt, pl), []) if pc != c6] if pl != "其他" else []
                    fb_c = [pc for pc in peers if (sdt, pc) in fb_set]
                else:
                    pl, peers, fb_c = str(c.get("plate", "")), list(c.get("plate_zt_codes", [])), list(c.get("plate_fb_codes", []))
                fb_ops = [float(q.get(fc, {}).get("opct", 0.0)) for fc in fb_c if fc in q]
                fb_yzs = [bool(q.get(fc, {}).get("is_yizi", False)) for fc in fb_c if fc in q]
                zt_ops = [float(q.get(zc, {}).get("opct", 0.0)) for zc in peers if zc in q]
                ho_cnt = sum(1 for x, y in zip(fb_ops, fb_yzs) if (not y) and x >= 0.03)
                yz_cnt = sum(1 for y in fb_yzs if y)
                pop_v = float(sum(zt_ops) / len(zt_ops)) if zt_ops else 0.0
                elo_v = float(ti["p_elo"]) if is_new else float(c.get("p_elo", 100.0))
                c2.update({"plate_fb_ho_cnt": ho_cnt, "plate_fb_yz_cnt": yz_cnt, "plate_peers_open_avg": pop_v, "p_elo": elo_v})
                ev = l34.score_single_3to4_v40_row(c2)
                pts = (3.0 if elo_v >= 115 else 0.0) + (4.0 if (ho_cnt >= 2 and yz_cnt == 0) else 0.0) + (-7.0 if yz_cnt >= 1 else 0.0) + (-10.0 if pop_v < -0.015 else 0.0)
                res_side[tag] = {"pl": pl, "elo": elo_v, "pts": pts, "sc": float(ev["score"]), "ok": bool(ev["passed_skeleton"])}
            rows.append({
                "dt": bdt, "c6": c6, "name": str(c.get("name", c6)), "open_pct": op, "buy_px": opn,
                "passed_skeleton": res_side["kpl"]["ok"], "plate_kpl": res_side["kpl"]["pl"], "plate_zsxq": res_side["zsxq"]["pl"],
                "p_elo_kpl": res_side["kpl"]["elo"], "p_elo_zsxq": res_side["zsxq"]["elo"],
                "pts_kpl": res_side["kpl"]["pts"], "pts_zsxq": res_side["zsxq"]["pts"],
                "sc_kpl": res_side["kpl"]["sc"], "sc_zsxq": res_side["zsxq"]["sc"],
            })
    df_tf = pd.DataFrame(rows)
    return eng.attach(df_tf, "dt", "c6") if not df_tf.empty else df_tf


def _build_4to5_dual_data(s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame, tf_030: dict, tf_080: dict, eng: ThreeWayThemeEngine) -> dict[str, Any]:
    all_dts = sorted(df_d18["dt_str"].unique().tolist())
    prev_td = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    s3_by_dt = {dt: set(grp["c6"]) for dt, grp in df_d18[df_d18["streak"] == 3].groupby("dt_str")}
    tr45_o, tr45_n = build_tracker_4to5(KPL_OLD, s3_by_dt, "2026-12-03"), build_tracker_4to5(KPL_NEW, s3_by_dt, "2026-12-03")
    df45 = p_trib["df45_full"].copy()
    df45["dt"] = df45["buy_date"].astype(str).str[:10]
    df45["c6"] = df45["c6"].astype(str).str.zfill(6)
    g45 = df45[(df45["dt"] <= "2026-11-11") & df45["gate_ok"].astype(bool)].copy().reset_index(drop=True)
    g45["sig_dt"] = g45["dt"].map(prev_td)
    p3b_o = np.array([tr45_o["plate_3b_map"].get((r.sig_dt, r.c6), 0) for r in g45.itertuples(index=False)], dtype=int)
    p3b_n = np.array([tr45_n["plate_3b_map"].get((r.sig_dt, r.c6), 0) for r in g45.itertuples(index=False)], dtype=int)
    pen_o = np.where(p3b_o >= 1, -6.0, 0.0)
    pen_n = np.where(p3b_n >= 1, -6.0, 0.0)
    df_h = spl._format_5y_4to5(g45)
    df_h["p3b_kpl"], df_h["p3b_zsxq"] = p3b_o, p3b_n
    df_h["pen_kpl"], df_h["pen_zsxq"] = pen_o, pen_n
    df_h["sc_kpl"] = df_h["score"].to_numpy(float)
    df_h["sc_zsxq"] = df_h["sc_kpl"] - pen_o + pen_n
    df_h["base_sc_no_p3b"] = df_h["sc_kpl"] - pen_o
    df_h = _attach_post_roles(df_h, "dt", "c6", eng)

    # Check holding Elo flips under max/min/avg/zsxq too
    elo_o, elo_n = tr45_o["kpl_stock_elo"], tr45_n["kpl_stock_elo"]
    st45 = ra_full["c_assets_aug"]["states_4to5"]
    elo_flip_modes = {}
    for mode in ("zsxq", "max", "min", "avg"):
        fl = []
        for r in df_h[df_h["sc_kpl"] >= 108.0].itertuples(index=False):
            for hdt, st_v in st45.get((str(r.dt), str(r.c6)), {}).items():
                if hdt < CUTOFF:
                    continue
                dp = prev_td.get(hdt, "")
                eo, en = float(elo_o.get((str(r.c6), dp), 100.0)), float(elo_n.get((str(r.c6), dp), 100.0))
                ev = en if mode == "zsxq" else (max(eo, en) if mode == "max" else (min(eo, en) if mode == "min" else 0.5 * (eo + en)))
                if (eo >= 135.0) != (ev >= 135.0):
                    fl.append((r.dt, r.c6, hdt, eo, en, ev))
        elo_flip_modes[mode] = fl

    # TF 4to5
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                         columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"])
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    tf30_45 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("4to5", [])}
    tf80_45 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("4to5", [])}
    tf_rows, need_c = [], set()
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
            is_top1 = bool((not yz) and op_px > 0 and op_pct >= top_op - 1e-6)
            c_o = dict(c)
            p3b_k = int(c.get("plate_3b_cnt", 0) or 0)
            p3b_z = int(tr45_n["plate_3b_map"].get((sdt, c6), 0))
            c_n = {**c, "plate_3b_cnt": p3b_z}
            ev_o = f45.score_fixed_4to5_row(c_o, open_px=op_px, open_pct=op_pct, is_yizi_open=yz, is_top1_4b_open=is_top1, b4_rival_cnt=b4_rival, threshold=114)
            ev_n = f45.score_fixed_4to5_row(c_n, open_px=op_px, open_pct=op_pct, is_yizi_open=yz, is_top1_4b_open=is_top1, b4_rival_cnt=b4_rival, threshold=114)
            gate_ok = ev_o["score"] >= 0
            if gate_ok:
                need_c.add(c6)
            tf_rows.append({
                "dt": bdt, "c6": c6, "name": str(c.get("name", c6)), "open_pct": op_pct, "buy_px": op_px,
                "gate_ok": gate_ok, "p3b_kpl": p3b_k, "p3b_zsxq": p3b_z,
                "pen_kpl": -6.0 if p3b_k >= 1 else 0.0, "pen_zsxq": -6.0 if p3b_z >= 1 else 0.0,
                "sc_kpl": float(ev_o["score"]), "sc_zsxq": float(ev_n["score"]),
            })
    df_tf = pd.DataFrame(tf_rows)
    if not df_tf.empty:
        df_tf = eng.attach(df_tf, "dt", "c6")
    csim = spl._build_tf_sim_context(p_trib, need_c) if need_c else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    cal_set = set(p_trib["tf_data_full"]["cal_w"])
    tf_sim = {}
    for r in df_tf[df_tf["gate_ok"]].itertuples(index=False):
        k = (r.dt, r.c6)
        if k in tf30_45:
            t3 = tf30_45[k]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            tf_sim[k] = {"exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]), "exit_hhmm": int(t3["exit_hhmm"]), "net_ret_030": r30, "net_ret_080": tf80_45.get(k, (1.0 + r30) / 0.997 * 0.992 - 1.0), "mtm_pairs_030": p30}
        else:
            s30, s80 = spl._sim_tf_one("4to5", r.dt, r.c6, r.name, float(r.sc_kpl), r.open_pct * 100.0, 925, r.buy_px, 0.0, csim, cal_set)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            tf_sim[k] = {"exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]), "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30}
    return {"df_h": df_h, "df_tf": df_tf, "tf_sim": tf_sim, "elo_flip_modes": elo_flip_modes}


def build_or_load_dual_cache(force: bool = False) -> dict[str, Any]:
    if CACHE_PKL.exists() and not force:
        with open(CACHE_PKL, "rb") as f:
            return pickle.load(f)
    t0 = time.time()
    print("[S9B] Building Dual-Table (KPL + ZSXQ) pool cache...", flush=True)
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
    eng = ThreeWayThemeEngine()

    d12_raw = _build_1to2_dual_data(s42, df_d18, eng)
    h12_cache, tf12_cache = _presim_1to2(d12_raw["df_h"], d12_raw["df_tf"], d12_raw["inv12"], s42, p_trib, tf_030, tf_080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("1to2", [])}
    d12 = {"df_h": d12_raw["df_h"], "df_tf": d12_raw["df_tf"], "h_cache": h12_cache, "tf_cache": tf12_cache, "tf30_12": tf30_12, "tf80_12": tf80_12}

    d23 = _build_2to3_dual_data(s42, ra_full, p_trib, df_d18, tf_030, tf_080, eng)
    d34 = _build_3to4_dual_data(s42, ra_full, p_trib, df_d18, tf_030, tf_080, eng)
    d45 = _build_4to5_dual_data(s42, ra_full, p_trib, df_d18, tf_030, tf_080, eng)

    bundle = {
        "cal": s42["cal"], "c300": s42["c300"], "c1k": s42["c1k"],
        "d12": d12, "d23": d23, "d34": d34, "d45": d45,
        "build_sec": round(time.time() - t0, 1),
    }
    CACHE_PKL.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PKL, "wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[S9B] Saved {CACHE_PKL.name} in {bundle['build_sec']}s", flush=True)
    return bundle


def eval_1to2_dual(
    bundle: dict[str, Any],
    h_mask: np.ndarray, h_sc: np.ndarray, hsv_off: np.ndarray, h_plate: np.ndarray, hsc_sim: np.ndarray,
    t_mask: np.ndarray, t_sc: np.ndarray, tsv_off: np.ndarray, t_plate: np.ndarray, tsc_sim: np.ndarray,
    h_lead: np.ndarray | None = None, t_lead: np.ndarray | None = None,
) -> dict[str, Any]:
    d12 = bundle["d12"]
    df_h, df_tf, hc, tc = d12["df_h"], d12["df_tf"], d12["h_cache"], d12["tf_cache"]
    tf30_12, tf80_12 = d12["tf30_12"], d12["tf80_12"]
    hl = h_lead if h_lead is not None else df_h["buy_open_lead_kpl"].to_numpy(float)
    tl = t_lead if t_lead is not None else df_tf["open_lead_kpl"].to_numpy(float)
    rows = []
    for idx in np.flatnonzero(h_mask):
        r = df_h.iloc[idx]
        d2, c6 = str(r["d2_dt"]), str(r["c6"]).zfill(6)
        do_dir = bool(int(r["gap_days"]) >= 3 and float(hsc_sim[idx]) >= 310.0 and float(hl[idx]) >= 0.025)
        sm = hc.get((d2, c6, do_dir))
        if sm is None:
            continue
        rows.append({
            "dt": d2, "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
            "c6": c6, "name": str(r["name"]), "plate": str(h_plate[idx]), "score": float(h_sc[idx]),
            "_sc_use": float(h_sc[idx]), "thr_eff": float(r["thr_vec"]),
            "net_ret_030": sm["net_ret_030"], "net_ret_080": sm["net_ret_080"], "mtm_pairs_030": sm["mtm_pairs_030"],
            "sort_key_extra": (float(hsv_off[idx]), 0.0), "open_pct": float(r["d2_o_pct"]),
            "exit_at_open": sm["exit_at_open"], "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    for idx in np.flatnonzero(t_mask):
        r = df_tf.iloc[idx]
        dt, c6 = str(r["dt"]), str(r["c6"]).zfill(6)
        do_dir = bool(bool(r["is_monday"]) and float(tsc_sim[idx]) >= 310.0 and float(tl[idx]) >= 0.025)
        k = (dt, c6)
        if k in tf30_12 and do_dir == bool(r["is_direct_o"]):
            t3 = tf30_12[k]
            if bool(t3.get("is_untrig", False)):
                continue
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80_12.get(k, (1.0 + r30) / 0.997 * 0.992 - 1.0)
            ed, bh, eh = str(t3["exit_date"])[:10], int(t3["buy_hhmm"]), int(t3["exit_hhmm"])
        else:
            sm = tc.get((dt, c6, do_dir))
            if sm is None:
                continue
            ed, bh, eh, r30, r80, p30 = sm["exit_dt"], sm["buy_hhmm"], sm["exit_hhmm"], sm["r30"], sm["r80"], sm["p30"]
        rows.append({
            "dt": dt, "exit_dt": ed, "buy_hhmm": bh, "exit_hhmm": eh, "c6": c6, "name": str(r["name"]),
            "plate": str(t_plate[idx]), "score": float(t_sc[idx]), "_sc_use": float(t_sc[idx]),
            "thr_eff": float(r["thr_vec"]), "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30,
            "sort_key_extra": (float(tsv_off[idx]), 0.0), "open_pct": float(r["open_pct"]),
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    pool = pd.DataFrame(rows)
    ev = sim_single_slot_s42(pool, "1to2", bundle["cal"], bundle["c300"], bundle["c1k"])
    return {"pool": pool, "ev": ev}


def eval_2to3_dual(
    bundle: dict[str, Any],
    h_mask: np.ndarray, h_sc: np.ndarray, h_psz: np.ndarray, h_plate: np.ndarray,
    t_mask: np.ndarray, t_sc: np.ndarray, t_psz: np.ndarray, t_plate: np.ndarray,
) -> dict[str, Any]:
    d23 = bundle["d23"]
    pm, hist_lu, sim_c = d23["pref_meta"], d23["hist_lu"], d23["hist_sim_cache"]
    h_rows = []
    for idx in np.flatnonzero(h_mask):
        r = pm.iloc[idx]
        k = (str(r["buy_date"]), str(r["code"]).zfill(6))
        if k in hist_lu:
            hr = hist_lu[k]
            h_rows.append({
                "dt": k[0], "exit_dt": hr["exit_dt"], "buy_hhmm": int(hr["buy_hhmm"]), "exit_hhmm": int(hr["exit_hhmm"]),
                "c6": k[1], "name": hr["name"], "plate": str(h_plate[idx]), "score": float(h_sc[idx]),
                "_sc_use": float(h_sc[idx]), "thr_eff": 90.0, "net_ret_030": float(hr["net_ret_030"]),
                "net_ret_080": float(hr["net_ret_080"]), "mtm_pairs_030": hr["mtm_pairs_030"],
                "sort_key_extra": (-float(r["open_pct"]), -float(h_psz[idx])), "open_pct": float(r["open_pct"]),
                "exit_at_open": bool(hr["exit_at_open"]), "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
        else:
            sm = sim_c[k]
            h_rows.append({
                "dt": k[0], "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
                "c6": k[1], "name": str(r["name"]), "plate": str(h_plate[idx]), "score": float(h_sc[idx]),
                "_sc_use": float(h_sc[idx]), "thr_eff": 90.0, "net_ret_030": sm["net_ret_030"],
                "net_ret_080": sm["net_ret_080"], "mtm_pairs_030": sm["mtm_pairs_030"],
                "sort_key_extra": (-float(r["open_pct"]), -float(h_psz[idx])), "open_pct": float(r["open_pct"]),
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            })
    t_rows = []
    tf_cands, tf30, tf80, tf_c = d23["tf_cands"], d23["tf30_23"], d23["tf80_23"], d23["tf_sim_cache"]
    for idx in np.flatnonzero(t_mask):
        r = tf_cands[idx]
        k = (r["dt"], r["c6"])
        if k in tf30:
            t3 = tf30[k]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30, r80 = float(t3["net_ret"]), tf80.get(k, (1.0 + float(t3["net_ret"])) / 0.997 * 0.992 - 1.0)
            ed, bh, eh = str(t3["exit_date"])[:10], int(t3["buy_hhmm"]), int(t3["exit_hhmm"])
        else:
            sm = tf_c[k]
            p30, r30, r80, ed, bh, eh = sm["mtm_pairs_030"], sm["net_ret_030"], sm["net_ret_080"], sm["exit_dt"], sm["buy_hhmm"], sm["exit_hhmm"]
        t_rows.append({
            "dt": r["dt"], "exit_dt": ed, "buy_hhmm": bh, "exit_hhmm": eh, "c6": r["c6"], "name": r["name"],
            "plate": str(t_plate[idx]), "score": float(t_sc[idx]), "_sc_use": float(t_sc[idx]), "thr_eff": 90.0,
            "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30,
            "sort_key_extra": (-r["op"], -float(t_psz[idx])), "open_pct": r["op"],
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    pool = pd.DataFrame(h_rows + t_rows)
    ev = sim_single_slot_s42(pool, "2to3", bundle["cal"], bundle["c300"], bundle["c1k"])
    return {"pool": pool, "ev": ev}


def eval_3to4_dual(
    bundle: dict[str, Any], h_mask: np.ndarray, h_sc: np.ndarray, h_plate: np.ndarray,
    exit_mode: str = "kpl", t_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    d34 = bundle["d34"]
    df_h = d34["df_h"]
    if t_mask is not None:
        assert not np.any(t_mask), "3to4 TF candidate passed unexpectedly; implement TF sim!"
    rows = []
    for idx in np.flatnonzero(h_mask):
        r = df_h.iloc[idx]
        upd = (r["ex_modes"] or {}).get(exit_mode) if exit_mode != "kpl" else None
        row = {
            "dt": r["dt"], "exit_dt": upd["exit_dt"] if upd else r["exit_dt"],
            "buy_hhmm": int(r["buy_hhmm"]), "exit_hhmm": upd["exit_hhmm"] if upd else int(r["exit_hhmm"]),
            "c6": r["c6"], "name": r["name"], "plate": str(h_plate[idx]), "score": float(h_sc[idx]),
            "_sc_use": float(h_sc[idx]), "thr_eff": 90.0,
            "net_ret_030": upd["net_ret_030"] if upd else float(r["net_ret_030"]),
            "net_ret_080": upd["net_ret_080"] if upd else float(r["net_ret_080"]),
            "mtm_pairs_030": upd["mtm_pairs_030"] if upd else r["mtm_pairs_030"],
            "sort_key_extra": (-int(r["buy_hhmm"]), float(r["prio_tie"])), "open_pct": float(r["open_pct"]),
            "exit_at_open": upd["exit_at_open"] if upd else bool(r["exit_at_open"]),
            "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        }
        rows.append(row)
    pool = pd.DataFrame(rows)
    ev = sim_single_slot_s42(pool, "3to4", bundle["cal"], bundle["c300"], bundle["c1k"])
    return {"pool": pool, "ev": ev}


def eval_4to5_dual(
    bundle: dict[str, Any], h_mask: np.ndarray, h_sc: np.ndarray, t_mask: np.ndarray, t_sc: np.ndarray,
) -> dict[str, Any]:
    d45 = bundle["d45"]
    df_h, df_tf, tf_sim = d45["df_h"], d45["df_tf"], d45["tf_sim"]
    rows = []
    for idx in np.flatnonzero(h_mask):
        r = df_h.iloc[idx]
        rows.append({
            "dt": r["dt"], "exit_dt": r["exit_dt"], "buy_hhmm": int(r["buy_hhmm"]), "exit_hhmm": int(r["exit_hhmm"]),
            "c6": r["c6"], "name": r["name"], "score": float(h_sc[idx]), "_sc_use": float(h_sc[idx]),
            "thr_eff": 114.0, "net_ret_030": float(r["net_ret_030"]), "net_ret_080": float(r["net_ret_080"]),
            "mtm_pairs_030": r["mtm_pairs_030"], "sort_key_extra": (0.0, 0.0), "open_pct": float(r["open_pct"]),
            "exit_at_open": bool(r["exit_at_open"]), "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    for idx in np.flatnonzero(t_mask):
        r = df_tf.iloc[idx]
        sm = tf_sim[(r["dt"], r["c6"])]
        rows.append({
            "dt": r["dt"], "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
            "c6": r["c6"], "name": r["name"], "score": float(t_sc[idx]), "_sc_use": float(t_sc[idx]),
            "thr_eff": 114.0, "net_ret_030": sm["net_ret_030"], "net_ret_080": sm["net_ret_080"],
            "mtm_pairs_030": sm["mtm_pairs_030"], "sort_key_extra": (0.0, 0.0), "open_pct": float(r["open_pct"]),
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    pool = pd.DataFrame(rows)
    ev = sim_single_slot_s42(pool, "4to5", bundle["cal"], bundle["c300"], bundle["c1k"])
    return {"pool": pool, "ev": ev}
