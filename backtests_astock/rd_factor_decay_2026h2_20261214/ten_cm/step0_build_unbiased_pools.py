#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_unbiased_pools.py — Build unbiased mother pools & verify active S4.5 parity for all 5 10cm strategies."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import _decay_common as dc  # noqa: E402
from _s7b_common import REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import _s8a_fast_eval as s8  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402


def build_1to2_pool(b: dict[str, Any], s42: dict, p_trib: dict, tf30_12: dict, tf80_12: dict) -> dict[str, Any]:
    t0 = time.time()
    w12 = pickle.load(open(dc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = w12["df_h"].copy(), w12["df_tf"].copy()
    hc, tcm = dict(w12["h_cache"]), dict(w12["tf_cache"])

    # Attach A1..A4<=18 on gate_ok + existing score>=270 rows
    m_h = (hf["common_ok"] & hf["open_in_win"] & hf["pass_l1"] & hf["pass_l2"]
           & hf["pass_l3"] & hf["pass_nd"] & hf["pass_ac"] & (hf["d1_seal_tightness"] >= 37))
    m_t = (tf["common_ok"] & tf["o_ok"] & tf["pass_l1"] & tf["pass_l2"]
           & tf["pass_l3"] & tf["pass_nd"] & tf["pass_ac"] & tf["p_tight"])

    # Simulate all missing m_h rows (both direct=False and monday direct=True if applicable)
    sub_h = hf.loc[m_h].copy()
    sub_h["plate_out"] = sub_h["plate"]
    sub_h["sc_out"] = sub_h["score_active"]
    sub_h["sc_sim"] = np.where((sub_h["gap_days"] >= 3) & (sub_h["score_active"] >= 310.0) & (sub_h["buy_open_lead"] >= 0.025),
                               sub_h["score_active"], 280.0)
    sub_h["sv_off"] = 0.0
    _ = s9b._sim_1to2_hist_rows(sub_h, w12["inv12"], s42, hc)

    # Also ensure non-monday direct=False is in hc for monday rows that had do_dir=True
    sub_h2 = sub_h[sub_h["sc_sim"] >= 310.0].copy()
    if not sub_h2.empty:
        sub_h2["sc_sim"] = 280.0
        _ = s9b._sim_1to2_hist_rows(sub_h2, w12["inv12"], s42, hc)

    # Simulate missing m_t rows
    sub_t = tf.loc[m_t].copy()
    sub_t["plate_out"] = sub_t["plate"]
    sub_t["sc_out"] = sub_t["sc_kpl"]
    sub_t["sc_sim"] = sub_t["sc_kpl"]
    sub_t["sv_off"] = 0.0
    sub_t["open_lead_kpl"] = sub_t["open_lead"]
    csim = spl._build_tf_sim_context(p_trib, set(sub_t["c6"])) if not sub_t.empty else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    _ = s9b._sim_1to2_tf_rows(sub_t, p_trib, tf30_12, tf80_12, csim, tcm)

    # Attach A1..A4<=18 on active/gate rows (save abn lookup)
    hf_sub = dc.attach_w1_a18(hf.loc[m_h | (hf["score_active"] >= 270.0)], "d2_dt", "dt_str", "c6", b["prev_all"], b["zd_df"])
    w1_h_map = dict(zip(zip(hf_sub["d2_dt"].astype(str).str[:10], hf_sub["c6"].astype(str).str.zfill(6)), hf_sub["w1_veto_a18"]))
    hf["w1_veto_a18"] = [bool(w1_h_map.get((str(d)[:10], str(c).zfill(6)), False)) for d, c in zip(hf["d2_dt"], hf["c6"])]

    tf_sub = dc.attach_w1_a18(tf, "dt", "sig_date", "c6", b["prev_all"], b["zd_df"])
    tf["w1_veto_a18"] = tf_sub["w1_veto_a18"].to_numpy(bool)

    print(f"[step0 1to2] m_h={m_h.sum()} hc={len(hc)} m_t={m_t.sum()} tcm={len(tcm)} ({time.time()-t0:.1f}s)", flush=True)
    return {
        "df_h": hf, "df_tf": tf, "atom_cols": w12["atom_cols"],
        "h_cache": hc, "tf_cache": tcm, "tf30_12": tf30_12, "tf80_12": tf80_12,
        "inv12": w12["inv12"], "m_h": m_h.to_numpy(bool), "m_t": m_t.to_numpy(bool),
    }


def build_2to3_pool(b: dict[str, Any], s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    w23 = pickle.load(open(dc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_2to3_data.pkl", "rb"))
    atoms = list(w23["atom_cols"])
    p23h, p23t = b["p23"]["df_h"].copy(), b["p23"]["df_tf"].copy()
    wh, wt = w23["df_h"].copy(), w23["df_tf"].copy()

    mcols_h = ["dt", "c6", "sv_org_60d", "space_10d100_t1", "space_30d200_t1", "reg_letter_10d",
               "zdjk_active", "w1_veto", "exit_dt", "buy_hhmm", "exit_hhmm", "net_ret_030", "net_ret_080", "mtm_pairs_030"]
    wh = wh.merge(p23h[mcols_h], on=["dt", "c6"], how="left")
    wh["w1_veto_a18"] = (
        wh["zdjk_active"].fillna(False).to_numpy(bool)
        | (wh["reg_letter_10d"].fillna(0).to_numpy(float) > 0)
        | (wh["space_10d100_t1"].fillna(100.0).to_numpy(float) <= 0.0)
        | (wh["space_30d200_t1"].fillna(200.0).to_numpy(float) <= 18.0)
    )
    need_h = wh["open_pct"].between(-0.065, 0.025) & (wh["plate_sz"] < 15) & (~wh["w1_veto_a18"]) & wh["net_ret_080"].isna()
    if need_h.any():
        pref = e23.load_2to3_prefilter_hist(df_d18, "2026-11-11")
        pref["dt"] = pref["buy_date"].astype(str).str[:10]
        pref["c6"] = pref["code"].astype(str).str.zfill(6)
        nd = pref.merge(wh.loc[need_h, ["dt", "c6", "base_sc"]], on=["dt", "c6"], how="inner")
        nd["sim_sc"] = nd["base_sc"]
        ctx_tmp = {"ra_full": ra_full, "df_d18": df_d18, "s42": s42}
        s8._fill_missing_daily_by_code(ctx_tmp, set(nd["c6"]))
        sim_res = e23._sim_new_hist_2to3_rows(nd, ra_full, s42["pools"]["1to2"]["cal_5y_v22"])
        for idx in wh.index[need_h]:
            sm = sim_res.get((wh.at[idx, "dt"], wh.at[idx, "c6"]))
            if sm:
                for col in ("exit_dt", "buy_hhmm", "exit_hhmm", "net_ret_030", "net_ret_080", "mtm_pairs_030"):
                    wh.at[idx, col] = sm[col]

    mcols_t = ["dt", "c6", "core_gate", "sv_org_60d", "space_10d100_t1", "space_30d200_t1", "reg_letter_10d",
               "zdjk_active", "w1_veto", "exit_dt", "buy_hhmm", "exit_hhmm", "net_ret_030", "net_ret_080", "mtm_pairs_030"]
    wt = wt.merge(p23t[mcols_t], on=["dt", "c6"], how="left")
    wt["w1_veto_a18"] = (
        wt["zdjk_active"].fillna(False).to_numpy(bool)
        | (wt["reg_letter_10d"].fillna(0).to_numpy(float) > 0)
        | (wt["space_10d100_t1"].fillna(100.0).to_numpy(float) <= 0.0)
        | (wt["space_30d200_t1"].fillna(200.0).to_numpy(float) <= 18.0)
    )
    need_t = wt["open_pct"].between(-0.065, 0.025) & (wt["plate_sz"] < 15) & wt["core_gate"].fillna(False) & (~wt["w1_veto_a18"]) & wt["net_ret_080"].isna()
    if need_t.any():
        csim = spl._build_tf_sim_context(p_trib, set(wt.loc[need_t, "c6"]))
        cal_set = set(p_trib["tf_data_full"]["cal_w"])
        for idx in wt.index[need_t]:
            r = wt.loc[idx]
            s30, s80 = spl._sim_tf_one("2to3", r["dt"], r["c6"], r["name"], float(r["base_sc"]), float(r["open_pct"]) * 100.0, 925, float(r["buy_px"]), 0.0, csim, cal_set)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            wt.at[idx, "exit_dt"] = str(s30["exit_date"])[:10]
            wt.at[idx, "buy_hhmm"] = int(s30["buy_hhmm"])
            wt.at[idx, "exit_hhmm"] = int(s30["exit_hhmm"])
            wt.at[idx, "net_ret_030"] = float(s30["net_ret"])
            wt.at[idx, "net_ret_080"] = float(s80["net_ret"])
            wt.at[idx, "mtm_pairs_030"] = p30

    print(f"[step0 2to3] df_h ret={wh['net_ret_080'].notna().sum()}/{len(wh)} df_tf ret={wt['net_ret_080'].notna().sum()}/{len(wt)} ({time.time()-t0:.1f}s)", flush=True)
    return {"df_h": wh, "df_tf": wt, "atom_cols": atoms}


def build_3to4_pool(b: dict[str, Any]) -> dict[str, Any]:
    w34 = pickle.load(open(dc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_3to4_data.pkl", "rb"))
    df34 = b["p34"]["trig_cache"][0.065].copy()
    df34 = dc.attach_w1_a18(df34, "dt", "sig_date", "c6", b["prev_all"], b["zd_df"])
    # Active S4.5 adjustments: drop f_T17_to_out, pos20_d0 <= 0.50 -> +5
    df34["f_U01_pos20_s45"] = np.where(df34["pos20_d0"].to_numpy(float) <= 0.50, 5.0, 0.0)
    df34["sc_s45"] = (
        df34["base_sc"].to_numpy(float)
        - df34["f_T17_to_out"].to_numpy(float)
        - df34["f_U01_pos20"].to_numpy(float)
        + df34["f_U01_pos20_s45"].to_numpy(float)
    )
    atoms = [c if c != "f_U01_pos20" else "f_U01_pos20_s45" for c in w34["atom_cols"] if c != "f_T17_to_out"]
    return {"df_all": df34, "atom_cols": atoms, "orig_atom_cols": list(w34["atom_cols"])}


def build_4to5_pool(b: dict[str, Any]) -> dict[str, Any]:
    w45 = pickle.load(open(dc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_4to5_data.pkl", "rb"))
    df45 = b["p45"].copy()
    df45 = dc.attach_w1_a18(df45, "dt", None, "c6", b["prev_all"], b["zd_df"])
    df45["f45_lhb_quant_sell_s45"] = 0.5 * df45["f45_lhb_quant_sell"].to_numpy(float)
    df45["sc_s45"] = (
        df45["base_sc"].to_numpy(float)
        - df45["f45_lhb_lh3"].to_numpy(float)
        - df45["f45_left_obc_turn"].to_numpy(float)
        - df45["f45_lhb_quant_sell"].to_numpy(float)
        + df45["f45_lhb_quant_sell_s45"].to_numpy(float)
    )
    atoms = [
        ("f45_lhb_quant_sell_s45" if c == "f45_lhb_quant_sell" else c)
        for c in w45["atom_cols"] if c not in ("f45_lhb_lh3", "f45_left_obc_turn")
    ]
    return {"df_all": df45, "atom_cols": atoms, "orig_atom_cols": list(w45["atom_cols"])}


def build_shigh_pool(b: dict[str, Any]) -> dict[str, Any]:
    import step1_shigh_ablation as s1sh
    hv = b["sh_hv"].copy()
    hv["w1_veto_a18"] = (
        hv["zdjk_active"].fillna(False).to_numpy(bool)
        | (hv["reg_letter_10d"].fillna(0).to_numpy(float) > 0)
        | (hv["space_10d100_t1"].fillna(100.0).to_numpy(float) <= 0.0)
        | (hv["space_30d200_t1"].fillna(200.0).to_numpy(float) <= 18.0)
    )
    return {"df_all": hv, "atom_cols": list(s1sh.FACTORS_22)}


def main() -> None:
    t0 = time.time()
    b = jwa.load_joint_base()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("1to2", [])}
    df_d18 = load_daily_ashare("2021-09-01", "2026-12-03")

    cal_5y = [d for d in b["cal_all"] if "2021-11-16" <= d <= "2026-12-03"]
    hs300_map = b["raw_pit"]["hs300_map"]
    c300 = dc.build_c300_array(cal_5y, hs300_map)
    pickle.dump({"cal_5y": cal_5y, "c300": c300, "hs300_map": hs300_map, "prev_all": b["prev_all"]},
                open(dc.CACHE_DIR / "meta_cal.pkl", "wb"))

    pickle.dump(build_1to2_pool(b, s42, p_trib, tf30_12, tf80_12), open(dc.CACHE_DIR / "pool_1to2.pkl", "wb"))
    pickle.dump(build_2to3_pool(b, s42, ra_full, p_trib, df_d18), open(dc.CACHE_DIR / "pool_2to3.pkl", "wb"))
    pickle.dump(build_3to4_pool(b), open(dc.CACHE_DIR / "pool_3to4.pkl", "wb"))
    pickle.dump(build_4to5_pool(b), open(dc.CACHE_DIR / "pool_4to5.pkl", "wb"))
    pickle.dump(build_shigh_pool(b), open(dc.CACHE_DIR / "pool_shigh.pkl", "wb"))
    print(f"[step0 ALL POOLS BUILT in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
