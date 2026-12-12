#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0a_sim_10cm_raw.py — Simulate & cache ALL pre-threshold raw candidates for 10cm 1to2/2to3/3to4/4to5 with S4.5 scores."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"

for _p in (W2A, SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207",
           SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204",
           SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
           SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine",
           SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2a_common as wc  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import _s8a_fast_eval as s8  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
from _s7b_common import AUDIT_DIR, REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402


def build_1to2_raw(s42: dict, p_trib: dict, tf30_12: dict, tf80_12: dict) -> pd.DataFrame:
    t0 = time.time()
    d12 = pickle.load(open(W2A / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"].copy(), d12["df_tf"].copy()

    # Hist raw pool: all rows passing structural gates BEFORE sp_v>=45 and score_active>=thr_vec thresholds
    mg_h = (
        hf["common_ok"].to_numpy(bool) & hf["open_in_win"].to_numpy(bool)
        & hf["pass_l1"].to_numpy(bool) & hf["pass_l2"].to_numpy(bool) & hf["pass_l3"].to_numpy(bool)
        & hf["pass_nd"].to_numpy(bool) & hf["pass_ac"].to_numpy(bool)
        & (hf["d1_seal_tightness"].to_numpy(float) >= 37.0)
    )
    sub_h = hf.loc[mg_h].copy().reset_index(drop=True)
    sub_h["plate_out"] = sub_h["plate"]
    sub_h["sc_out"] = sub_h["score_active"]
    sub_h["sc_sim"] = sub_h["score_active"]
    sub_h["sv_off"] = 0.0
    h_cache = dict(d12["h_cache"])
    sim_h = s9b._sim_1to2_hist_rows(sub_h, d12["inv12"], s42, h_cache)
    sim_h_lu = {(r["dt"], r["c6"]): r for r in sim_h.to_dict("records")}

    # TF raw pool
    mg_t = (
        tf["common_ok"].to_numpy(bool) & tf["o_ok"].to_numpy(bool)
        & tf["pass_l1"].to_numpy(bool) & tf["pass_l2"].to_numpy(bool) & tf["pass_l3"].to_numpy(bool)
        & tf["pass_nd"].to_numpy(bool) & tf["pass_ac"].to_numpy(bool) & tf["p_tight"].to_numpy(bool)
    )
    sub_t = tf.loc[mg_t].copy().reset_index(drop=True)
    sub_t["plate_out"] = sub_t["plate"]
    sub_t["sc_out"] = sub_t["sc_kpl"]
    sub_t["sc_sim"] = sub_t["sc_kpl"]
    sub_t["sv_off"] = 0.0
    sub_t["open_lead_kpl"] = sub_t["open_lead"]
    csim = spl._build_tf_sim_context(p_trib, set(sub_t["c6"])) if not sub_t.empty else {"daily_by_code": {}, "b1m": {}, "b5m": {}}
    tf_cache = dict(d12["tf_cache"])
    sim_t = s9b._sim_1to2_tf_rows(sub_t, p_trib, tf30_12, tf80_12, csim, tf_cache)
    sim_t_lu = {(r["dt"], r["c6"]): r for r in sim_t.to_dict("records")}

    # Normalize & stack hist + tf with ALL atom columns
    sig_date_h = pd.to_datetime(sub_h["dt_str"], format="%Y%m%d", errors="coerce").dt.strftime("%Y-%m-%d").fillna(sub_h["dt_str"].astype(str))
    rows = []
    atom_cols = d12["atom_cols"]
    for src_tag, df_s, lu_s, is_tf in [("hist", sub_h, sim_h_lu, False), ("tf", sub_t, sim_t_lu, True)]:
        for idx, r in df_s.iterrows():
            dt_col = r["dt"] if is_tf else r["d2_dt"]
            sd_col = r["sig_date"] if is_tf else sig_date_h.iat[idx]
            c6 = str(r["c6"]).zfill(6)
            sm = lu_s.get((dt_col, c6))
            if sm is None:
                continue
            sc_v = float(r["sc_kpl"] if is_tf else r["score_active"])
            sp_v = float(r["sp_kpl"] if is_tf else r["sp_v"])
            thr_v = float(r["thr_vec"])
            rec = {
                "dt": dt_col, "sig_date": sd_col, "c6": c6, "name": str(r["name"]), "plate": str(r["plate"]),
                "is_tf": is_tf, "s45_score": sc_v, "sp_score": sp_v, "thr_vec": thr_v,
                "s45_margin": sc_v - thr_v,
                "pass_s45_base": bool((sc_v >= thr_v) and (sp_v >= 45.0)),
                "open_pct": float(r["open_pct"] if is_tf else r["d2_o_pct"]),
                "dd20_d0": float(r["dd20_d0"] if is_tf else r["f_dd20_d0"]),
                "pos20_d0": float(r["pos20_d0"] if is_tf else r["f_pos20_d0"]),
                "clean_brk60": bool(r["clean_brk60"]),
                "to": float(r["to"]), "mcap": float(r["mcap"]),
                "t1_real_turn": float(r["t1_real_turn"]) if pd.notna(r["t1_real_turn"]) else np.nan,
                "net_ret_080": float(sm["net_ret_080"]), "net_ret_030": float(sm["net_ret_030"]),
                "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
                "mtm_pairs_030": sm["mtm_pairs_030"], "exit_at_open": sm["exit_at_open"],
                "sv_off": float(r["f_v18_t3"]),
            }
            for ac in atom_cols:
                rec[ac] = float(r[ac])
            rows.append(rec)
    out = pd.DataFrame(rows)
    print(f"[1to2 raw] {len(out)} simulated trades (pass_s45_base={out['pass_s45_base'].sum()}) in {time.time()-t0:.1f}s", flush=True)
    return out


def build_2to3_raw(s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    d23 = pickle.load(open(W2A / "_cache/w2a_2to3_data.pkl", "rb"))
    df_h, df_tf = d23["df_h"].copy(), d23["df_tf"].copy()
    hist_lu, sim_hc = dict(d23["hist_lu"]), dict(d23["hist_sim_cache"])

    need_h_idx = [i for i in range(len(df_h)) if (df_h.at[i, "dt"], df_h.at[i, "c6"]) not in hist_lu and (df_h.at[i, "dt"], df_h.at[i, "c6"]) not in sim_hc]
    if need_h_idx:
        pref_raw = e23.load_2to3_prefilter_hist(df_d18, "2026-11-11")
        nd = pref_raw.iloc[need_h_idx].copy()
        nd["sim_sc"] = df_h.loc[need_h_idx, "base_sc"].to_numpy()
        ctx_tmp = {"ra_full": ra_full, "df_d18": df_d18, "s42": s42}
        s8._fill_missing_daily_by_code(ctx_tmp, set(nd["code"].astype(str).str.zfill(6)))
        sim_hc.update(e23._sim_new_hist_2to3_rows(nd, ra_full, s42["pools"]["1to2"]["cal_5y_v22"]))

    rows = []
    atom_cols = d23["atom_cols"]
    for i in range(len(df_h)):
        r = df_h.iloc[i]
        bd, c6 = r["dt"], str(r["c6"]).zfill(6)
        if (bd, c6) in hist_lu:
            sm = hist_lu[(bd, c6)]
            getf = (lambda k: sm[k]) if isinstance(sm, dict) else (lambda k: getattr(sm, k))
            rec_sim = {"exit_dt": str(getf("exit_dt"))[:10], "buy_hhmm": int(getf("buy_hhmm")), "exit_hhmm": int(getf("exit_hhmm")),
                       "net_ret_030": float(getf("net_ret_030")), "net_ret_080": float(getf("net_ret_080")),
                       "mtm_pairs_030": getf("mtm_pairs_030"), "exit_at_open": bool(getf("exit_at_open"))}
        elif (bd, c6) in sim_hc:
            sm = sim_hc[(bd, c6)]
            rec_sim = {"exit_dt": str(sm["exit_dt"])[:10], "buy_hhmm": int(sm["buy_hhmm"]), "exit_hhmm": int(sm["exit_hhmm"]),
                       "net_ret_030": float(sm["net_ret_030"]), "net_ret_080": float(sm["net_ret_080"]),
                       "mtm_pairs_030": sm["mtm_pairs_030"], "exit_at_open": False}
        else:
            continue
        sc_v = float(r["base_sc"])
        rec = {
            "dt": bd, "sig_date": str(r["sig_date"])[:10], "c6": c6, "name": str(r["name"]),
            "plate": str(r["plate"]), "plate_sz": int(r["plate_sz"]), "is_tf": False,
            "s45_score": sc_v, "thr_vec": 90.0, "s45_margin": sc_v - 90.0,
            "pass_s45_base": bool(bool(r["bmask"]) and (int(r["plate_sz"]) < 15) and (sc_v >= 90.0)),
            "open_pct": float(r["open_pct"]), "bmask": bool(r["bmask"]), "lock_top10": float(r["lock_top10"]),
            "d2_real_turn": float(r["d2_real_turn"]) if pd.notna(r["d2_real_turn"]) else np.nan,
            **rec_sim,
        }
        for ac in atom_cols:
            rec[ac] = float(r[ac])
        rows.append(rec)

    tf30, tf80, tf_sc = d23["tf30_23"], d23["tf80_23"], dict(d23["tf_sim_cache"])
    need_t = [i for i in range(len(df_tf)) if bool(df_tf.at[i, "buyable"]) and (df_tf.at[i, "dt"], df_tf.at[i, "c6"]) not in tf30 and (df_tf.at[i, "dt"], df_tf.at[i, "c6"]) not in tf_sc]
    if need_t:
        csim = spl._build_tf_sim_context(p_trib, set(df_tf.loc[need_t, "c6"]))
        cal_set = set(p_trib["tf_data_full"]["cal_w"])
        for i in need_t:
            rt = df_tf.loc[i]
            s30, s80 = spl._sim_tf_one("2to3", rt["dt"], rt["c6"], rt["name"], float(rt["base_sc"]), float(rt["open_pct"]) * 100.0, 925, float(rt["buy_px"]), 0.0, csim, cal_set)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            tf_sc[(rt["dt"], rt["c6"])] = {"exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
                                            "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30}
    for i in range(len(df_tf)):
        r = df_tf.iloc[i]
        if not bool(r["buyable"]):
            continue
        bd, c6 = r["dt"], str(r["c6"]).zfill(6)
        if (bd, c6) in tf30:
            t3 = tf30[(bd, c6)]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80.get((bd, c6), (1.0 + r30) / 0.997 * 0.992 - 1.0)
            rec_sim = {"exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]), "exit_hhmm": int(t3["exit_hhmm"]),
                       "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30, "exit_at_open": False}
        elif (bd, c6) in tf_sc:
            rec_sim = {**tf_sc[(bd, c6)], "exit_at_open": False}
        else:
            continue
        sc_v = float(r["base_sc"])
        rec = {
            "dt": bd, "sig_date": str(r["sig_date"])[:10], "c6": c6, "name": str(r["name"]),
            "plate": str(r["plate"]), "plate_sz": int(r["plate_sz"]), "is_tf": True,
            "s45_score": sc_v, "thr_vec": 90.0, "s45_margin": sc_v - 90.0,
            "pass_s45_base": bool(bool(r["nonpsz_ok"]) and (int(r["plate_sz"]) < 15) and (sc_v >= 90.0)),
            "open_pct": float(r["open_pct"]), "bmask": bool(r["nonpsz_ok"]), "lock_top10": float(r["lock_top10"]),
            "d2_real_turn": float(r["d2_real_turn"]) if pd.notna(r["d2_real_turn"]) else np.nan,
            **rec_sim,
        }
        for ac in atom_cols:
            rec[ac] = float(r[ac])
        rows.append(rec)
    out = pd.DataFrame(rows)
    print(f"[2to3 raw] {len(out)} simulated trades (pass_s45_base={out['pass_s45_base'].sum()}) in {time.time()-t0:.1f}s", flush=True)
    return out


def build_3to4_and_4to5_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    d34 = pickle.load(open(W2A / "_cache/w2a_3to4_data.pkl", "rb"))["df_all"].copy()
    d34["c6"] = d34["c6"].astype(str).str.zfill(6)
    d34["dt"] = d34["dt"].astype(str).str[:10]
    d34["sig_date"] = d34["sig_date"].astype(str).str[:10]
    # S4.5 upgrade: drop f_T17_to_out, add S34_pos20_50 (+5 if 0.40 < pos20_d0 <= 0.50)
    pos20_delta = np.where((d34["pos20_d0"] > 0.40) & (d34["pos20_d0"] <= 0.50) & (d34["f_U01_pos20"] == 0.0), 5.0, 0.0)
    d34["f_U01_pos20_s45"] = d34["f_U01_pos20"] + pos20_delta
    d34["s45_score"] = d34["base_sc"] - d34["f_T17_to_out"] + pos20_delta
    d34["thr_vec"] = 90.0
    d34["s45_margin"] = d34["s45_score"] - 90.0
    d34["pass_s45_base"] = d34["can_buy"].astype(bool) & d34["bmask"].astype(bool) & (d34["s45_score"] >= 90.0)
    d34_buy = d34[d34["can_buy"].astype(bool) & d34["net_ret_080"].notna()].copy().reset_index(drop=True)

    d45 = pickle.load(open(W2A / "_cache/w2a_4to5_data.pkl", "rb"))["df_all"].copy()
    d45["c6"] = d45["c6"].astype(str).str.zfill(6)
    d45["dt"] = d45["dt"].astype(str).str[:10]
    # Attach sig_date from SFC calendar (prev trading day)
    import pyarrow.parquet as pq
    cal = sorted({str(x)[:10] for x in pq.read_table(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date"]).column("date").to_pylist()})
    prev_m = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    d45["sig_date"] = d45["dt"].map(prev_m)
    # S4.5 U3b: drop f45_lhb_lh3 & f45_left_obc_turn, halve f45_lhb_quant_sell (-5 -> -2.5)
    d45["f45_lhb_quant_sell_s45"] = 0.5 * d45["f45_lhb_quant_sell"]
    d45["s45_score"] = d45["base_sc"] - d45["f45_lhb_lh3"] - d45["f45_left_obc_turn"] - 0.5 * d45["f45_lhb_quant_sell"]
    d45["thr_vec"] = 114.0
    d45["s45_margin"] = d45["s45_score"] - 114.0
    d45["pass_s45_base"] = d45["can_buy"].astype(bool) & (d45["s45_score"] >= 114.0)
    d45_buy = d45[d45["can_buy"].astype(bool) & d45["net_ret_080"].notna()].copy().reset_index(drop=True)
    print(f"[3to4 raw] {len(d34_buy)} buyable (pass={d34_buy['pass_s45_base'].sum()}) | [4to5 raw] {len(d45_buy)} buyable (pass={d45_buy['pass_s45_base'].sum()})")
    return d34_buy, d45_buy


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")

    r12 = build_1to2_raw(s42, p_trib, tf30_12, tf80_12)
    r23 = build_2to3_raw(s42, ra_full, p_trib, df_d18)
    r34, r45 = build_3to4_and_4to5_raw()

    r12.to_pickle(CACHE_DIR / "raw_1to2.pkl")
    r23.to_pickle(CACHE_DIR / "raw_2to3.pkl")
    r34.to_pickle(CACHE_DIR / "raw_3to4.pkl")
    r45.to_pickle(CACHE_DIR / "raw_4to5.pkl")
    print(f"[step0a DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
