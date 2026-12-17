#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_pool_builders.py — Exact 2025..2026 full-scored pool builders for all 8 strategies."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w2_common import FD_DIR, QUAR, SFC_PQ, SIM, THR_MAP


def mtm30_to_80_json(pairs_raw: Any, r30: float, r80: float) -> str:
    """Convert 30bps mtm_pairs list/json to 80bps JSON string for S6.1 forward mirror."""
    if not pairs_raw:
        return "[]"
    ps = json.loads(pairs_raw) if isinstance(pairs_raw, str) else list(pairs_raw)
    if not ps:
        return "[]"
    rat = (1.0 + float(r80)) / max(1e-8, 1.0 + float(r30))
    out = [[str(d)[:10], float(m)] for d, m in ps]
    out[-1][1] = float(out[-1][1]) * rat
    return json.dumps(out)


def _norm_row(
    sid: str, bd: str, sd: str, ed: str, bh: int, eh: int, c6: str, nm: str,
    sc: float, thr: float, tier: str, r80: float, mtm80: str,
    untrig: bool = False, tie_bps: float = 0.0, is_wide: bool = False,
) -> dict[str, Any]:
    r120 = (1.0 + float(r80)) / 0.992 * 0.988 - 1.0 if np.isfinite(r80) else np.nan
    return {
        "sid": sid, "buy_date": str(bd)[:10], "sig_date": str(sd)[:10], "exit_date": str(ed)[:10],
        "buy_hhmm": int(bh), "exit_hhmm": int(eh), "code6": str(c6).zfill(6), "name": str(nm),
        "score": float(sc), "thr": float(thr), "margin": float(sc - thr), "tier": tier,
        "net_ret_080": float(r80) if np.isfinite(r80) else np.nan,
        "net_ret_120": float(r120) if np.isfinite(r120) else np.nan,
        "mtm_pairs_json": mtm80, "is_untrig": bool(untrig), "tie_amt_bps": float(tie_bps),
        "is_wide": bool(is_wide), "legs_json": None, "is_pass_base": bool(sc >= thr),
    }


def build_2to3_pool(prev_all: dict[str, str]) -> pd.DataFrame:
    p23 = pickle.load(open(FD_DIR / "ten_cm/_cache/pool_2to3.pkl", "rb"))
    rows = []
    for is_tf, df in [(False, p23["df_h"]), (True, p23["df_tf"])]:
        m = (
            (df["dt"].astype(str) >= "2025-01-01")
            & df["open_pct"].between(-0.065, 0.025)
            & (df["plate_sz"].to_numpy(int) < 15)
            & (~df["w1_veto_a18"].to_numpy(bool))
            & (df["sv_org_60d"].fillna(0).to_numpy(int) < 20)
            & df["net_ret_080"].notna()
        )
        if is_tf:
            m &= df["core_gate"].fillna(False).to_numpy(bool)
        for r in df.loc[m].itertuples(index=False):
            bd = str(r.dt)[:10]
            sd = str(getattr(r, "sig_date", "") or "")[:10]
            if not sd or not sd[:4].isdigit():
                sd = prev_all.get(bd, "")
            sc = float(r.base_sc)
            tier = "2to3_S(>=96)" if sc >= 96.0 else "2to3_A(90-95)"
            mtm80 = mtm30_to_80_json(r.mtm_pairs_030, r.net_ret_030, r.net_ret_080)
            rows.append(_norm_row("s_2to3", bd, sd, r.exit_dt, r.buy_hhmm, r.exit_hhmm, r.c6, r.name, sc, 90.0, tier, r.net_ret_080, mtm80))
    return pd.DataFrame(rows)


def build_3to4_pool(prev_all: dict[str, str]) -> pd.DataFrame:
    df = pickle.load(open(FD_DIR / "ten_cm/_cache/pool_3to4.pkl", "rb"))["df_all"]
    m = (df["dt"].astype(str) >= "2025-01-01") & df["can_buy"].to_numpy(bool) & df["bmask"].to_numpy(bool) & (~df["w1_veto_a18"].to_numpy(bool))
    rows = []
    for r in df.loc[m].itertuples(index=False):
        bd = str(r.dt)[:10]
        sd = str(getattr(r, "sig_date", "") or "")[:10]
        if not sd or not sd[:4].isdigit():
            sd = prev_all.get(bd, "")
        sc = float(r.sc_s45)
        tier = "3to4_S(>=102)" if sc >= 102.0 else "3to4_A(90-101)"
        mtm80 = mtm30_to_80_json(r.mtm_pairs_030, r.net_ret_030, r.net_ret_080)
        rec = _norm_row("s_3to4", bd, sd, r.exit_dt, r.buy_hhmm, r.exit_hhmm, r.c6, r.name, sc, 90.0, tier, r.net_ret_080, mtm80)
        rec["prio_tie"] = float(getattr(r, "prio_tie", 0.0) or 0.0)
        rows.append(rec)
    return pd.DataFrame(rows)


def build_4to5_pool(prev_all: dict[str, str]) -> pd.DataFrame:
    df = pickle.load(open(FD_DIR / "ten_cm/_cache/pool_4to5.pkl", "rb"))["df_all"]
    m = (df["dt"].astype(str) >= "2025-01-01") & df["can_buy"].to_numpy(bool) & df["in_base_pool"].fillna(False).to_numpy(bool) & (~df["w1_veto_a18"].to_numpy(bool))
    rows = []
    for r in df.loc[m].itertuples(index=False):
        bd = str(r.dt)[:10]
        sd = prev_all.get(bd, "")
        sc = float(r.sc_s45)
        mtm80 = mtm30_to_80_json(r.mtm_pairs_030, r.net_ret_030, r.net_ret_080)
        rows.append(_norm_row("s_4to5", bd, sd, r.exit_dt, r.buy_hhmm, r.exit_hhmm, r.c6, r.name, sc, 114.0, "4to5", r.net_ret_080, mtm80))
    return pd.DataFrame(rows)


def build_shigh_pool(prev_all: dict[str, str]) -> pd.DataFrame:
    d = pickle.load(open(FD_DIR / "ten_cm/_cache/pool_shigh.pkl", "rb"))["df_all"]
    op2 = d["op2"].to_numpy(float)
    veto = (
        (d["buy_date"].astype(str) < "2025-01-01")
        | (~d["sim_ok"].fillna(False).to_numpy(bool)) | (op2 > 0.045) | (op2 < -0.065)
        | d["s_reg"].fillna(False).to_numpy(bool) | d["tox"].fillna(False).to_numpy(bool)
        | (d["ex_reg5"].fillna(0).to_numpy(float) >= 2) | (d["lh1"].fillna(0).to_numpy(float) >= 3)
        | d["us_drop_veto"].fillna(False).to_numpy(bool) | d["early_launch_veto"].fillna(False).to_numpy(bool)
        | (d["d1_to"].fillna(0).to_numpy(float) > 35.0) | d["w1_veto_a18"].to_numpy(bool)
    )
    rows = []
    for r in d.loc[~veto].itertuples(index=False):
        bd = str(r.buy_date)[:10]
        sd = str(getattr(r, "sig_date", "") or "")[:10]
        if not sd or not sd[:4].isdigit():
            sd = prev_all.get(bd, "")
        sc = float(r.base_v51)
        if sc >= 88.0 and bool(getattr(r, "in_pion_sweet", False)):
            sc += 6.0
        tier = "high_S(>=96)" if sc >= 96.0 else "high_A(88-95)"
        untrig = bool(getattr(r, "is_untrig", False))
        r30 = 0.0 if untrig else float(r.net_ret_030)
        r80 = 0.0 if untrig else float(r.net_ret_080)
        mtm80 = "[]" if untrig else mtm30_to_80_json(r.mtm_030, r30, r80)
        rec = _norm_row("s_high", bd, sd, r.exit_date, r.buy_hhmm, r.exit_hhmm, r.code6, r.name, sc, 88.0, tier, r80, mtm80, untrig=untrig, tie_bps=float(getattr(r, "tie_amt_bps", 0.0) or 0.0))
        rec["in_pion_sweet"] = bool(getattr(r, "in_pion_sweet", False))
        rows.append(rec)
    return pd.DataFrame(rows)


def build_1to2_pool(prev_all: dict[str, str], zd_df: pd.DataFrame) -> pd.DataFrame:
    sys.path.insert(0, str(FD_DIR / "ten_cm"))
    import _decay_common as dc  # noqa: E402
    import _s42_pool_lib as spl  # noqa: E402
    import _s9b_dual_lib as s9b  # noqa: E402

    w12 = pickle.load(open(QUAR / "rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation/_cache/w2a_1to2_data.pkl", "rb"))
    s42 = pickle.load(open(SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl", "rb"))
    p_trib = pickle.load(open(QUAR / "rd_v25_all7_human_factor_tribunal_20261203/_cache/tribunal_precomp.pkl", "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    import step4_merged_portfolio_comparison as s4  # noqa: E402
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}

    hf = w12["df_h"]
    hf = hf[hf["d2_dt"].astype(str) >= "2025-01-01"].copy().reset_index(drop=True)
    tf = w12["df_tf"]
    tf = tf[tf["dt"].astype(str) >= "2025-01-01"].copy().reset_index(drop=True)
    hc, tcm = dict(w12["h_cache"]), dict(w12["tf_cache"])

    m_h = (
        hf["common_ok"] & hf["open_in_win"] & hf["pass_l1"] & hf["pass_l2"] & hf["pass_l3"]
        & hf["pass_nd"] & hf["pass_ac"] & (hf["d1_seal_tightness"] >= 37.0)
        & ((hf["sp_v"] >= 45.0) | ((hf["gap_days"] >= 3) & (hf["sp_v"] >= 38.0)))
    )
    hf_sub = dc.attach_w1_a18(hf.loc[m_h].copy(), "d2_dt", "dt_str", "c6", prev_all, zd_df)
    hf_sub = hf_sub[~hf_sub["w1_veto_a18"].to_numpy(bool)].copy()
    hf_sub["margin"] = hf_sub["score_active"] - hf_sub["thr_vec"]
    sim_h = hf_sub[hf_sub["margin"] >= -40.0].copy()
    sim_h["plate_out"] = sim_h["plate"]
    sim_h["sc_out"] = sim_h["score_active"]
    sim_h["sc_sim"] = np.where((sim_h["gap_days"] >= 3) & (sim_h["score_active"] >= 310.0) & (sim_h["buy_open_lead"] >= 0.025), sim_h["score_active"], 280.0)
    sim_h["sv_off"] = 0.0
    df_hs = s9b._sim_1to2_hist_rows(sim_h, w12["inv12"], s42, hc)

    rows = []
    if not df_hs.empty:
        # map thr_vec from sim_h
        thr_lu = dict(zip(zip(sim_h["d2_dt"].astype(str), sim_h["c6"].astype(str).str.zfill(6)), sim_h["thr_vec"].astype(float)))
        sd_lu = dict(zip(zip(sim_h["d2_dt"].astype(str), sim_h["c6"].astype(str).str.zfill(6)), sim_h["dt_str"].astype(str)))
        for r in df_hs.to_dict("records"):
            bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
            sc = float(r["_sc_use"])
            thr = thr_lu.get((bd, c6), 304.8)
            tier = "1to2_S(>=340)" if sc >= 340.0 else ("1to2_A(304.8-339.9)" if sc >= thr else "1to2_Near")
            untrig = bool(r.get("is_untrig", False))
            r30 = 0.0 if untrig else float(r["net_ret_030"])
            r80 = 0.0 if untrig else float(r["net_ret_080"])
            mtm80 = "[]" if untrig else mtm30_to_80_json(r["mtm_pairs_030"], r30, r80)
            rows.append(_norm_row("s_1to2", bd, sd_lu.get((bd, c6), prev_all.get(bd, "")), r["exit_dt"], r["buy_hhmm"], r["exit_hhmm"], c6, r["name"], sc, thr, tier, r80, mtm80, untrig=untrig))

    m_t = (
        tf["common_ok"] & tf["o_ok"] & tf["pass_l1"] & tf["pass_l2"] & tf["pass_l3"]
        & tf["pass_nd"] & tf["pass_ac"] & tf["p_tight"]
        & ((tf["sp_kpl"] >= 45.0) | (tf["is_monday"] & (tf["sp_kpl"] >= 38.0)))
    )
    tf_sub = dc.attach_w1_a18(tf.loc[m_t].copy(), "dt", "sig_date", "c6", prev_all, zd_df)
    tf_sub = tf_sub[~tf_sub["w1_veto_a18"].to_numpy(bool)].copy()
    tf_sub = tf_sub[(tf_sub["sc_kpl"] - tf_sub["thr_vec"]) >= -40.0].copy()
    if not tf_sub.empty:
        tf_sub["plate_out"] = tf_sub["plate"]; tf_sub["sc_out"] = tf_sub["sc_kpl"]
        tf_sub["sc_sim"] = tf_sub["sc_kpl"]; tf_sub["sv_off"] = 0.0; tf_sub["open_lead_kpl"] = tf_sub["open_lead"]
        csim = spl._build_tf_sim_context(p_trib, set(tf_sub["c6"]))
        df_ts = s9b._sim_1to2_tf_rows(tf_sub, p_trib, tf30_12, tf80_12, csim, tcm)
        thr_lu_t = dict(zip(zip(tf_sub["dt"].astype(str), tf_sub["c6"].astype(str).str.zfill(6)), tf_sub["thr_vec"].astype(float)))
        sd_lu_t = dict(zip(zip(tf_sub["dt"].astype(str), tf_sub["c6"].astype(str).str.zfill(6)), tf_sub["sig_date"].astype(str)))
        for r in df_ts.to_dict("records"):
            bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
            sc = float(r["_sc_use"])
            thr = thr_lu_t.get((bd, c6), 304.8)
            tier = "1to2_S(>=340)" if sc >= 340.0 else ("1to2_A(304.8-339.9)" if sc >= thr else "1to2_Near")
            untrig = bool(r.get("is_untrig", False))
            r30 = 0.0 if untrig else float(r["net_ret_030"])
            r80 = 0.0 if untrig else float(r["net_ret_080"])
            mtm80 = "[]" if untrig else mtm30_to_80_json(r["mtm_pairs_030"], r30, r80)
            rows.append(_norm_row("s_1to2", bd, sd_lu_t.get((bd, c6), prev_all.get(bd, "")), r["exit_dt"], r["buy_hhmm"], r["exit_hhmm"], c6, r["name"], sc, thr, tier, r80, mtm80, untrig=untrig))
    return pd.DataFrame(rows)


def build_20cm_pools(prev_all: dict[str, str]) -> pd.DataFrame:
    sys.path.insert(0, str(FD_DIR / "synth"))
    sys.path.insert(0, str(SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track3_20cm_3legs"))
    import _t3_bucket_lib as tbl  # noqa: E402
    import step1_20cm_prep as prep  # noqa: E402

    t3 = pickle.load(open(QUAR / "rd_s44_boundary_slope_audit_20261210/track3_20cm_3legs/_cache_track3.pkl", "rb"))
    d25 = t3["d25_80"].copy()
    d25["buy_date"] = d25["buy_date"].astype(str).str[:10]
    d25["sig_date"] = d25["sig_date"].astype(str).str[:10]
    d25["code6"] = d25["code6"].astype(str).str.zfill(6)

    # Load PIT margin_elig from SFC_PQ on sig_date
    codes = sorted(d25["code6"].unique().tolist())
    sfc_m = pq.read_table(SFC_PQ, columns=["date", "code6", "margin_elig"], filters=[("code6", "in", codes), ("date", ">=", "2025-01-01")]).to_pandas()
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    sfc_m["code6"] = sfc_m["code6"].astype(str).str.zfill(6)
    me_map = dict(zip(zip(sfc_m["date"], sfc_m["code6"]), sfc_m["margin_elig"].fillna(0.0).to_numpy(float)))
    d25["t1_margin_elig"] = [me_map.get((sd, c6), 0.0) for sd, c6 in zip(d25["sig_date"], d25["code6"])]

    a_ok = (
        tbl.w1_ok_mask(d25)
        & (d25["space_10d100_t1"].fillna(100.0).to_numpy(float) > 0.0)
        & (d25["space_30d200_t1"].fillna(200.0).to_numpy(float) > 18.0)
    )
    d25 = d25.loc[a_ok].copy().reset_index(drop=True)

    rows = []
    # L4
    l4 = d25[(d25["sid"] == "s_20cm_l4_v11") & d25["open_ret"].between(-0.10 - 1e-9, -0.03 + 1e-9)].copy()
    l4 = l4[(l4["t1_margin_elig"] > 0.5) & (l4["sw2_max_stk"].fillna(0.0) < 4.0) & (l4["mkt_ice_3d_max"].fillna(0) < 3) & (~l4["is_ov_veto"].fillna(False))].copy()
    f_sr_s45 = prep.pwl(l4["sr"].to_numpy(float), [0.099, 0.10, 0.15], [0.0, -2.5, -5.0])
    yz = l4["yz20"].to_numpy(float)
    f_yz_s45 = np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0))
    l4["sc_s45"] = l4["score"].to_numpy(float) + ((f_sr_s45 - l4["f_sr"].to_numpy(float)) + (f_yz_s45 - l4["f_yz20"].to_numpy(float))) / prep.SD_L4 * 10.0
    for r in l4.itertuples(index=False):
        rows.append(_norm_row("s_20cm_l4_v11", r.buy_date, r.sig_date, r.exit_date, r.buy_hhmm, r.exit_hhmm, r.code6, r.name, float(r.sc_s45), 70.0, "L4_V11_DeepOpen", float(r.net_ret), str(r.mtm_pairs_json), untrig=bool(r.is_untrig), tie_bps=float(r.tie_amt_bps)))

    # L2
    l2 = d25[(d25["sid"] == "s_20cm_l2_inst") & (d25["fund_same_chg"].fillna(0.0) < 8.0)].copy()
    rk_new = np.where(l2["amt_rk"] == 1, 1.0, np.where(l2["amt_rk"] == 2, 0.6, 0.3))
    pz = l2["p_zt_cnt"].fillna(0.0).to_numpy(float)
    d_core_delta = 3.0 * prep.pwl(pz, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - l2["rk_wt"].to_numpy(float))
    l2["sc_pre_s45"] = l2["score_pre_c2"].to_numpy(float) + d_core_delta / prep.SD_L2 * 10.0
    c2_el = l2["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
    l2["sc_s45"] = np.where((l2["sc_pre_s45"] >= 70.0) & c2_el, np.maximum(70.01, l2["sc_pre_s45"] - 5.0), l2["sc_pre_s45"])
    for r in l2.itertuples(index=False):
        rec = _norm_row("s_20cm_l2_inst", r.buy_date, r.sig_date, r.exit_date, r.buy_hhmm, r.exit_hhmm, r.code6, r.name, float(r.sc_s45), 70.0, "L2_Inst", float(r.net_ret), str(r.mtm_pairs_json), untrig=bool(r.is_untrig), tie_bps=float(r.tie_amt_bps))
        rec["sc_pre_c2"] = float(r.sc_pre_s45)
        rec["l2_c2_yield_elig"] = bool(r.l2_c2_yield_elig)
        rows.append(rec)

    # L1
    l1 = d25[(d25["sid"] == "s_20cm_l1_lowopen") & (d25["sw2_max_stk"].fillna(0.0) < 4.0) & (~d25["is_ov_veto"].fillna(False))].copy()
    for r in l1.itertuples(index=False):
        rows.append(_norm_row("s_20cm_l1_lowopen", r.buy_date, r.sig_date, r.exit_date, r.buy_hhmm, r.exit_hhmm, r.code6, r.name, float(r.score), 70.0, "L1_LowOpen", float(r.net_ret), str(r.mtm_pairs_json), untrig=bool(r.is_untrig), tie_bps=float(r.tie_amt_bps)))
    return pd.DataFrame(rows)


def attach_fjoint_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach exact F_Joint overhead features (dd20_hl, pos20_cc, runup_20d_hl, oh20, days60)."""
    w1_dir = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w1_1to2_2to3_and_features"
    s61_pq = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/s61_overhead_features_all.parquet"
    cols = ["dd20_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"]
    ref = pd.read_parquet(s61_pq, columns=["strategy_id", "buy_date", "code6"] + cols)
    fmap = {
        (str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): {c: getattr(r, c) for c in cols}
        for r in ref.itertuples(index=False)
    }
    out = df.copy()
    need_mask = out["sid"].isin(["s_1to2", "s_3to4", "s_20cm_l1_lowopen"])
    miss_codes = {
        str(r.code6).zfill(6)
        for r in out.loc[need_mask].itertuples(index=False)
        if (str(r.sid), str(r.buy_date)[:10], str(r.code6).zfill(6)) not in fmap
    }
    if miss_codes:
        if str(w1_dir) not in sys.path:
            sys.path.insert(0, str(w1_dir))
        import step1_build_overhead_features as ob  # noqa: E402
        stk_map = ob.load_stock_series_with_amt(miss_codes)
        for r in out.loc[need_mask].itertuples(index=False):
            key = (str(r.sid), str(r.buy_date)[:10], str(r.code6).zfill(6))
            if key in fmap:
                continue
            stk = stk_map.get(key[2])
            sd = str(r.sig_date)[:10]
            if stk is None or sd not in stk["d2i"]:
                continue
            i_sig = stk["d2i"][sd]
            sk_n = int(stk["streak"][i_sig]) if stk["is_zt"][i_sig] else 1
            if r.sid == "s_3to4" and sk_n < 3:
                sk_n = 3
            ws = max(0, i_sig - max(1, sk_n))
            feats = ob.compute_ws_overhead_features(stk, ws)
            fmap[key] = {c: feats.get(c, np.nan) for c in cols}

    for c in cols:
        out[c] = [
            fmap.get((str(r.sid), str(r.buy_date)[:10], str(r.code6).zfill(6)), {}).get(c, np.nan)
            for r in out.itertuples(index=False)
        ]
    return out
