#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""gen_f5_preann.py: 28 strictly PIT Earnings Preannouncement factors (Streaming RSS < 950MB)."""
from __future__ import annotations
import os, sys, gc, json, time, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import DATA, get_eval_slice, within_sw_rank_pct, register_factors, check_mem

POS, SPOS, NEG = {"预增", "略增", "扭亏", "续盈", "减亏"}, {"预增", "扭亏"}, {"预减", "略减", "首亏", "续亏", "增亏"}

def _fill_win(T_all, N, ev_map, c6_j, w, vals_map=None, default=0.0):
    m = np.full((T_all, N), default, dtype=np.float32)
    for c6, ais in ev_map.items():
        j = c6_j.get(c6)
        if j is None: continue
        vs = vals_map[c6] if vals_map is not None else None
        for k, ai in enumerate(ais):
            m[ai:min(ais[k + 1] if k + 1 < len(ais) else T_all, ai + w), j] = vs[k] if vs is not None else 1.0
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", required=True)
    args = ap.parse_args()
    t0, mdir = time.time(), args.mmap_dir
    rdir, fdir = f"{mdir}/raw", f"{mdir}/factors"
    dates_all, _, codes, i0, T_all, T_e = get_eval_slice(mdir)
    N = len(codes); c6_j = {str(c): j for j, c in enumerate(codes)}

    pred = pd.read_parquet(f"{DATA}/a_earnings_preannounce_pit_2015_2026.parquet")
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred["rpt"] = pd.to_datetime(pred["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[pred["ntc"] <= args.cutoff].copy()
    pred["ai"] = np.searchsorted(dates_all, pred["ntc"].to_numpy(dtype="<U10"), side="right").astype(np.int32)
    pred = pred[pred["ai"] < T_all].copy()
    pred["amp_mid"] = ((pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0).fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
    pred["amt_mid"] = ((pred["PREDICT_AMT_LOWER"] + pred["PREDICT_AMT_UPPER"]) / 2.0).fillna(pred["PREDICT_AMT_LOWER"]).fillna(pred["PREDICT_AMT_UPPER"])
    pred["tight"] = 1.0 / (1.0 + (pred["ADD_AMP_UPPER"] - pred["ADD_AMP_LOWER"]).abs().fillna(50.0) / np.maximum(pred["amp_mid"].abs().fillna(20.0), 20.0))

    prio = {"归属于上市公司股东的净利润": 0, "净利润": 1, "扣除非经常性损益后的净利润": 2}
    p_np = pred[pred["PREDICT_FINANCE"].isin(prio.keys())].copy()
    p_np["_pr"] = p_np["PREDICT_FINANCE"].map(prio).astype(np.int8)
    p_np = p_np.sort_values(["c6", "ai", "_pr", "rpt"]).drop_duplicates(["c6", "ai"], keep="first").reset_index(drop=True)
    p_ded = pred[pred["PREDICT_FINANCE"] == "扣除非经常性损益后的净利润"].sort_values(["c6", "ai", "rpt"]).drop_duplicates(["c6", "ai"], keep="last")
    p_rev = pred[pred["PREDICT_FINANCE"].isin(["营业收入", "扣除后营业收入", "主营业务收入"])].sort_values(["c6", "ai", "rpt"]).drop_duplicates(["c6", "ai"], keep="last")

    ts = pd.read_parquet(f"{DATA}/a_three_statements_pit_2015_2026.parquet", columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT", "np_yoy"])
    ts = ts[ts["NOTICE_DATE"] <= args.cutoff].copy()
    ts["ai"] = np.searchsorted(dates_all, ts["NOTICE_DATE"].to_numpy(dtype="<U10"), side="right").astype(np.int32)
    ts = ts[ts["ai"] < T_all].sort_values(["ai", "code", "report_date"])
    ts_fy = ts[ts["report_date"].str.endswith("12-31")][["code", "ai", "PARENT_NETPROFIT"]].rename(columns={"code": "c6", "PARENT_NETPROFIT": "last_fy_np"}).drop_duplicates(["c6", "ai"], keep="last")
    ts_np = ts[["code", "ai", "np_yoy"]].rename(columns={"code": "c6", "np_yoy": "act_np_yoy"}).drop_duplicates(["c6", "ai"], keep="last")

    p_np = p_np.sort_values(["ai", "c6"])
    p_np = pd.merge_asof(p_np, ts_fy.sort_values(["ai", "c6"]), on="ai", by="c6", direction="backward")
    p_np = pd.merge_asof(p_np, ts_np.sort_values(["ai", "c6"]), on="ai", by="c6", direction="backward")
    qm = p_np["rpt"].str.slice(5, 7).astype(np.int32) // 3
    rest = np.where(qm == 4, 0.0, p_np["last_fy_np"].fillna(0.0) - p_np["PREYEAR_SAME_PERIOD"].fillna(0.0))
    p_np["imp_np"] = np.where(qm == 4, p_np["amt_mid"], np.where(p_np["last_fy_np"].notna() & p_np["PREYEAR_SAME_PERIOD"].notna(), p_np["amt_mid"] + rest, p_np["amt_mid"] * (4.0 / np.maximum(qm, 1))))
    p_np["surp"] = np.clip(p_np["amp_mid"] - p_np["act_np_yoy"] * 100.0, -300.0, 500.0)
    p_np = p_np.sort_values(["c6", "ai", "rpt"]).reset_index(drop=True)
    p_np["rev_slope"] = np.clip(p_np["amp_mid"] - p_np.groupby("c6")["amp_mid"].shift(1), -300.0, 300.0)
    p_np["is_pos"] = p_np["PREDICT_TYPE"].isin(POS).astype(np.float32)
    p_np["is_spos"] = p_np["PREDICT_TYPE"].isin(SPOS).astype(np.float32)
    p_np["is_neg"] = p_np["PREDICT_TYPE"].isin(NEG).astype(np.float32)
    p_np["net_sc"] = np.where(p_np["is_spos"] > 0, 1.0, np.where(p_np["is_pos"] > 0, 0.5, np.where(p_np["is_neg"] > 0, -1.0, 0.0))).astype(np.float32)
    del pred, ts, ts_fy, ts_np; gc.collect()

    items = []
    def _save(k, arr):
        np.save(f"{fdir}/{k}.npy", np.asarray(arr, dtype=np.float32))
        items.append({"factor": k, "kind": "preannounce"})

    def _ev(df_s, mc, vc=None):
        ev, vm = {}, {}
        sub = df_s if mc is None else df_s[df_s[mc] > 0]
        for c6, g in sub.groupby("c6", sort=False):
            ev[c6] = g["ai"].to_numpy(np.int32)
            if vc: vm[c6] = g[vc].to_numpy(np.float32)
        return ev, vm

    ep_ev, _ = _ev(p_np, "is_pos"); esp_ev, _ = _ev(p_np, "is_spos"); eng_ev, _ = _ev(p_np, "is_neg")
    _save("f5_pre_pos_30d", _fill_win(T_all, N, ep_ev, c6_j, 30)[i0:])
    pos_60 = _fill_win(T_all, N, ep_ev, c6_j, 60)[i0:]; _save("f5_pre_pos_60d", pos_60)
    _save("f5_pre_pos_90d", _fill_win(T_all, N, ep_ev, c6_j, 90)[i0:])
    _save("f5_pre_strong_pos_60d", _fill_win(T_all, N, esp_ev, c6_j, 60)[i0:])
    _save("f5_pre_neg_60d_neg", -_fill_win(T_all, N, eng_ev, c6_j, 60)[i0:])

    amt5 = np.load(f"{rdir}/amt5.npy", mmap_mode="r")[i0:]; amt20 = np.load(f"{rdir}/amt20.npy", mmap_mode="r")[i0:]
    ret10 = np.load(f"{rdir}/ret_10d.npy", mmap_mode="r")[i0:]; ret20 = np.load(f"{rdir}/ret_20d.npy", mmap_mode="r")[i0:]
    _save("f5_pre_vol_absorb_win", np.where(amt20 > 0, pos_60 * np.clip(amt5 / amt20, 0, 5.0), 0.0))
    _save("f5_pre_post_ret_lag_drift", pos_60 * (-np.clip(ret20, -0.3, 0.5)))
    _save("f5_pre_post_steady_up", pos_60 * np.clip(ret10, -0.2, 0.3))
    del pos_60, amt5, amt20, ret10, ret20; gc.collect()

    e_ded, v_ded = _ev(p_ded, None, "amp_mid"); _save("f5_pre_deduct_amp_mid_90d", np.clip(_fill_win(T_all, N, e_ded, c6_j, 90, v_ded, np.nan)[i0:], -150, 500))
    e_rev, v_rev = _ev(p_rev, None, "amp_mid"); _save("f5_pre_rev_amp_mid_90d", np.clip(_fill_win(T_all, N, e_rev, c6_j, 90, v_rev, np.nan)[i0:], -100, 500))
    del p_ded, p_rev; gc.collect()

    # Fill remaining continuous metrics one by one
    trad_e = np.load(f"{rdir}/tradable_T.npy", mmap_mode="r")[i0:].copy()
    sw2_e = np.load(f"{rdir}/sw_l2.npy", mmap_mode="r")[i0:].copy()
    sw3_e = np.load(f"{rdir}/sw_l3.npy", mmap_mode="r")[i0:].copy()
    with open(f"{rdir}/sw_vocab.json", encoding="utf-8") as f: vocab = json.load(f)
    unk2, unk3 = vocab["unk2"], vocab["unk3"]

    def _fill_col(df_x, col, win=90, default=np.nan, clp=None):
        m = np.full((T_all, N), default, dtype=np.float32)
        for c6, g in df_x.groupby("c6", sort=False):
            j = c6_j.get(c6)
            if j is None: continue
            ais = g["ai"].to_numpy(np.int32); vs = g[col].to_numpy(np.float32)
            if clp is not None: vs = np.clip(vs, clp[0], clp[1])
            for k in range(len(ais)):
                hi = min(ais[k + 1] if k + 1 < len(ais) else T_all, ais[k] + win)
                if np.isfinite(vs[k]): m[ais[k]:hi, j] = vs[k]
        return m[i0:]

    net_e = _fill_col(p_np, "net_sc", 60, 0.0); _save("f5_pre_net_score_60d", net_e)
    _save(f"f5_pre_net_score_60d_sw2_pct", within_sw_rank_pct(net_e, sw2_e, trad_e, unk2, 4))
    _save(f"f5_pre_net_score_60d_sw3_pct", within_sw_rank_pct(net_e, sw3_e, trad_e, unk3, 3)); del net_e

    amp_e = _fill_col(p_np, "amp_mid", 90, np.nan, (-150, 500)); _save("f5_pre_amp_mid_90d", amp_e)
    _save("f5_pre_amp_mid_90d_sw2_pct", within_sw_rank_pct(amp_e, sw2_e, trad_e, unk2, 4))
    _save("f5_pre_amp_mid_90d_sw3_pct", within_sw_rank_pct(amp_e, sw3_e, trad_e, unk3, 3))
    _save("f5_pre_amp_lower_90d", _fill_col(p_np, "ADD_AMP_LOWER", 90, np.nan, (-150, 500)))
    _save("f5_pre_tightness_90d", _fill_col(p_np, "tight", 90, np.nan))
    surp_e = _fill_col(p_np, "surp", 90, np.nan); _save("f5_pre_surprise_vs_ttm", surp_e)
    _save("f5_pre_surprise_vs_ttm_sw2_pct", within_sw_rank_pct(surp_e, sw2_e, trad_e, unk2, 4))
    _save("f5_pre_surprise_vs_ttm_sw3_pct", within_sw_rank_pct(surp_e, sw3_e, trad_e, unk3, 3)); del surp_e
    _save("f5_pre_up_revision_slope", _fill_col(p_np, "rev_slope", 90, np.nan))

    fresh = np.zeros((T_all, N), dtype=np.float32)
    for c6, g in p_np.groupby("c6", sort=False):
        j = c6_j.get(c6)
        if j is None: continue
        ais, ns = g["ai"].to_numpy(np.int32), g["net_sc"].to_numpy(np.float32)
        for k in range(len(ais)):
            lo = ais[k]; hi = min(ais[k + 1] if k + 1 < len(ais) else T_all, lo + 90)
            fresh[lo:hi, j] = np.exp(-np.arange(hi - lo, dtype=np.float32) / 20.0) * np.sign(ns[k])
    _save("f5_pre_freshness_decay", fresh[i0:]); del fresh

    imp_e = _fill_col(p_np, "imp_np", 90, np.nan); tmv = np.load(f"{rdir}/total_mv_yi.npy", mmap_mode="r")[i0:]
    imp_ep = np.where((tmv > 0) & np.isfinite(imp_e), np.clip(imp_e / (tmv * 1e8), -0.5, 0.5), np.nan).astype(np.float32)
    del imp_e, tmv
    _save("f5_pre_implied_ep", imp_ep)
    _save("f5_pre_implied_ep_sw2_pct", within_sw_rank_pct(imp_ep, sw2_e, trad_e, unk2, 4))
    _save("f5_pre_implied_ep_sw3_pct", within_sw_rank_pct(imp_ep, sw3_e, trad_e, unk3, 3))
    _save("f5_pre_implied_peg_inv", np.where((imp_ep > 0) & np.isfinite(amp_e), np.clip(np.clip(amp_e, 1.0, 300.0) * imp_ep / 100.0, 0.0, 20.0), np.nan))
    ep_e = np.load(f"{fdir}/f2_ep_ttm.npy")
    _save("f5_pre_implied_ep_vs_act", imp_ep - ep_e)

    register_factors(f"{mdir}/factor_manifest.json", "F5_Preannounce_Catalyst", items)
    check_mem("gen_f5_preann")
    print(f"[F5 DONE] count={len(items)}, elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
