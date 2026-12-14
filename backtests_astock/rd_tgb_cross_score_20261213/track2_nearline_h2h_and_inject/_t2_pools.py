#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t2_pools.py — Build rolling-PIT TGB-enriched ctx & per-strategy passing/near-threshold pools."""
from __future__ import annotations

import json
import pickle
import sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _t2_common import LONG_HI, LONG_LO, SFC_PQ, SIM, attach_tgb_cols

import pyarrow.parquet as pq  # noqa: E402
import _jw_builders_t2 as jb2  # noqa: E402
import _jw_builders_t3 as jb3  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t3_bucket_lib as tbl  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402
import step1_shigh_ablation as s1  # noqa: E402


def attach_tgb_to_ctx_pit(ctx: dict[str, Any], tgb: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Attach rolling PIT TGB stock + theme columns onto all 9 aligned ctx['pit'] tables."""
    pa = ctx["base"]["prev_all"]
    out: dict[str, pd.DataFrame] = {}
    for k, pdf in ctx["pit"].items():
        out[k] = attach_tgb_cols(pdf, tgb, pa, buy_col="buy_date", sig_col="sig_date", code_col="code6")
    return out


_SFC_ABN_CACHE: dict[tuple[str, str], tuple[int, bool]] | None = None


def _get_sfc_abn_map() -> dict[tuple[str, str], tuple[int, bool]]:
    global _SFC_ABN_CACHE
    if _SFC_ABN_CACHE is None:
        t = pq.read_table(
            SFC_PQ, columns=["date", "code6", "reg_letter_10d", "zdjk_active"],
            filters=[("date", ">=", "2025-12-01"), ("date", "<=", "2026-12-11")],
        ).to_pandas()
        t["date"] = t["date"].astype(str).str[:10]
        t["code6"] = t["code6"].astype(str).str.zfill(6)
        _SFC_ABN_CACHE = {
            (r.date, r.code6): (int(r.reg_letter_10d or 0), bool(r.zdjk_active))
            for r in t.itertuples(index=False)
        }
    return _SFC_ABN_CACHE


def _enrich_and_filter_a34(df: pd.DataFrame, base: dict[str, Any], sid: str) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    recs = df.to_dict("records")
    ref80 = base["ref80"]
    sfc_abn = _get_sfc_abn_map()
    need_abn = []
    for r in recs:
        r["sid"] = sid
        bd, c6 = str(r["buy_date"])[:10], str(r["code6"]).zfill(6)
        r.setdefault("sig_date", base["prev_all"].get(bd, ""))
        k_ref = (sid, bd, c6, bool(r.get("is_untrig", False)))
        if k_ref in ref80:
            rr = ref80[k_ref]
            for ac in ("space_10d100_t1", "space_30d200_t1", "reg_letter_10d", "zdjk_active", "zdjk_json_same_dt", "reg_risk_10d"):
                r[ac] = rr.get(ac, 0.0)
        else:
            need_abn.append(r)
    if need_abn:
        sh2a._enrich_new_rows(need_abn, base["prev_all"], base["dm"], base["abn_cache"])
        for r in need_abn:
            sd, c6 = str(r.get("sig_date", ""))[:10], str(r["code6"]).zfill(6)
            if (sd, c6) in sfc_abn:
                rl, zd = sfc_abn[(sd, c6)]
                r["reg_letter_10d"] = max(int(r.get("reg_letter_10d", 0) or 0), rl)
                r["zdjk_active"] = bool(r.get("zdjk_active", False)) or zd
    out = pd.DataFrame(recs)
    return jb2.apply_custom_a34(out, 0.0, 18.0)


def _filter_zdjk_fn(df: pd.DataFrame, base: dict[str, Any]) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    zd_fn, pa = base["zdjk_fn"], base["prev_all"]
    keep = []
    for r in df.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        sd = pa.get(bd, str(getattr(r, "sig_date", ""))[:10])
        keep.append(not bool(zd_fn(sd, bd, str(r.code6).zfill(6))))
    return df.loc[keep].reset_index(drop=True)


def _build_1to2_pool(base: dict[str, Any]) -> pd.DataFrame:
    d12 = base["d12"]
    hf, tf = d12["df_h"], d12["df_tf"]
    hc, tcm, tf30, tf80 = d12["h_cache"], d12["tf_cache"], d12["tf30_12"], d12["tf80_12"]
    b_pk, b_ut = pat12._eval_1to2_raw(d12)
    # Full pass masks (before sequential pk_map dedup) to catch same-day Rank #2+
    rows = []
    mh_hard = (
        hf["common_ok"] & hf["pass_l1"] & hf["pass_l2"] & hf["pass_l3"] & hf["pass_nd"]
        & hf["pass_ac"] & (hf["d1_seal_tightness"] >= 37.0) & (hf["sp_v"] >= 45.0) & hf["open_in_win"]
    )
    mh_pass = mh_hard & (hf["score_active"] >= hf["thr_vec"])
    hf_sub = hf[(mh_hard & (hf["score_active"] >= 250.0) | mh_pass) & hf["d2_dt"].between(LONG_LO, LONG_HI)].copy()
    for r in hf_sub.itertuples(index=False):
        bd, c6, sc = str(r.d2_dt)[:10], str(r.c6).zfill(6), float(r.score_active)
        thr = float(r.thr_vec)
        do_dir = bool(int(r.gap_days) >= 3 and sc >= 310.0 and float(r.buy_open_lead) >= 0.025)
        sm = hc.get((bd, c6, do_dir)) or hc.get((bd, c6, False))
        is_ut = sm is None
        r80 = 0.0 if is_ut else float(sm["net_ret_080"])
        in_v3 = ((bd, c6) in b_pk) or ((bd, c6) in b_ut)
        is_pass = in_v3 or (sc >= thr)
        rows.append({
            "buy_date": bd, "sig_date": str(r.dt_str)[:10], "code6": c6, "name": str(r.name),
            "sid": "s_1to2", "score": sc, "thr": thr, "gap": sc - thr,
            "is_pass": bool(is_pass), "in_v3_pk": ((bd, c6) in b_pk),
            "is_untrig": is_ut, "net_ret_080": r80, "buy_hhmm": 935 if is_ut else int(sm["buy_hhmm"]),
            "tie_amt_bps": float(base["assets"]["bps_lu"].get((bd, c6), 0.0)),
            "rank_tuple": (0, -sc, 935 if is_ut else int(sm["buy_hhmm"]), c6),
        })

    mt_hard = (
        tf["common_ok"] & tf["pass_l1"] & tf["pass_l2"] & tf["pass_ac"]
        & tf["p_tight"] & tf["o_ok"] & tf["pass_l3"] & tf["pass_nd"] & (tf["sp_kpl"] >= 45.0)
    )
    mt_pass = mt_hard & (tf["sc_kpl"] >= tf["thr_vec"])
    tf_sub = tf[(mt_hard & (tf["sc_kpl"] >= 250.0) | mt_pass) & tf["dt"].between(LONG_LO, LONG_HI)].copy()
    for r in tf_sub.itertuples(index=False):
        bd, c6, sc = str(r.dt)[:10], str(r.c6).zfill(6), float(r.sc_kpl)
        thr = float(r.thr_vec)
        do_dir = bool(bool(r.is_monday) and sc >= 310.0 and float(r.open_lead) >= 0.025)
        k = (bd, c6)
        r80, bhh, is_ut = 0.0, 935, True
        if k in tf30 and do_dir == bool(r.is_direct_o):
            t3 = tf30[k]
            is_ut = bool(t3.get("is_untrig", False))
            if not is_ut:
                r80 = float(tf80.get(k, (1.0 + float(t3["net_ret"])) / 0.997 * 0.992 - 1.0))
                bhh = int(t3["buy_hhmm"])
        else:
            sm = tcm.get(k + (do_dir,)) or tcm.get(k + (False,))
            if sm is not None:
                is_ut, r80, bhh = False, float(sm["net_ret_080"]), int(sm["buy_hhmm"])
        in_v3 = (k in b_pk) or (k in b_ut)
        is_pass = in_v3 or (sc >= thr)
        rows.append({
            "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
            "sid": "s_1to2", "score": sc, "thr": thr, "gap": sc - thr,
            "is_pass": bool(is_pass), "in_v3_pk": (k in b_pk),
            "is_untrig": is_ut, "net_ret_080": r80, "buy_hhmm": bhh,
            "tie_amt_bps": float(base["assets"]["bps_lu"].get((bd, c6), 0.0)),
            "rank_tuple": (0, -sc, bhh, c6),
        })
    # Also include any remaining b_pk/b_ut rows (e.g. m_t2 / m_mon / fb) not already caught
    seen_ks = {(x["buy_date"], x["code6"]) for x in rows}
    for k, r in sorted(b_pk.items()):
        if LONG_LO <= k[0] <= LONG_HI and k not in seen_ks:
            seen_ks.add(k)
            rows.append({
                "buy_date": k[0], "sig_date": base["prev_all"].get(k[0], ""), "code6": k[1], "name": str(r["name"]),
                "sid": "s_1to2", "score": float(r["_sc"]), "thr": 304.8, "gap": float(r["_sc"]) - 304.8,
                "is_pass": True, "in_v3_pk": True, "is_untrig": False, "net_ret_080": float(r["net_ret_080"]),
                "buy_hhmm": int(r["buy_hhmm"]), "tie_amt_bps": float(base["assets"]["bps_lu"].get(k, 0.0)),
                "rank_tuple": (0, -float(r["_sc"]), int(r["buy_hhmm"]), k[1]),
            })
    for k, (bd, c6, nm, sc_v, op, bhh, ehh) in sorted(b_ut.items()):
        if LONG_LO <= bd <= LONG_HI and (bd, c6) not in seen_ks:
            seen_ks.add((bd, c6))
            rows.append({
                "buy_date": bd, "sig_date": base["prev_all"].get(bd, ""), "code6": c6, "name": str(nm),
                "sid": "s_1to2", "score": float(sc_v), "thr": 304.8, "gap": float(sc_v) - 304.8,
                "is_pass": True, "in_v3_pk": False, "is_untrig": True, "net_ret_080": 0.0,
                "buy_hhmm": int(bhh), "tie_amt_bps": float(base["assets"]["bps_lu"].get((bd, c6), 0.0)),
                "rank_tuple": (0, -float(sc_v), int(bhh), c6),
            })
    out = _enrich_and_filter_a34(pd.DataFrame(rows), base, "s_1to2")
    return _filter_zdjk_fn(out, base)


def _build_2to3_pool(base: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for is_tf, df in [(False, base["p23"]["df_h"]), (True, base["p23"]["df_tf"])]:
        m = (
            df["dt"].astype(str).str[:10].between(LONG_LO, LONG_HI)
            & (~df["w1_veto"].fillna(False)) & df["open_pct"].between(-0.065, 0.025)
            & (df["plate_sz"] < 15) & df["net_ret_080"].notna()
            & (df["space_10d100_t1"].fillna(100.0) > 0.0) & (df["space_30d200_t1"].fillna(200.0) > 18.0)
            & (~((df["dt"].astype(str) >= "2025-01-01") & (df["sv_org_60d"] >= 20)))
            & (~df["zdjk_active"].fillna(False)) & (df["reg_letter_10d"].fillna(0) == 0)
        )
        if is_tf:
            m &= df["core_gate"].fillna(False)
        for r in df.loc[m].itertuples(index=False):
            bd, c6, sc = str(r.dt)[:10], str(r.c6).zfill(6), float(r.base_sc)
            rows.append({
                "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
                "sid": "s_2to3", "score": sc, "thr": 90.0, "gap": sc - 90.0,
                "is_pass": bool(sc >= 90.0), "is_untrig": False,
                "net_ret_080": float(r.net_ret_080), "buy_hhmm": int(r.buy_hhmm),
                "tie_amt_bps": float(base["assets"]["bps_lu"].get((bd, c6), 0.0)),
                "rank_tuple": (0, -sc, -float(r.open_pct), -float(r.plate_sz), c6),
            })
    return _filter_zdjk_fn(pd.DataFrame(rows), base)


def _build_3to4_pool(base: dict[str, Any]) -> pd.DataFrame:
    df = base["p34"]["trig_cache"][0.065].copy()
    sc = (df["base_sc"] - df["f_T17_to_out"] - df["f_U01_pos20"] + np.where(df["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
    df["use_sc"] = sc
    m = df["dt"].astype(str).str[:10].between(LONG_LO, LONG_HI) & df["bmask"].fillna(False) & df["can_buy"].fillna(False) & df["net_ret_080"].notna()
    sub = df.loc[m].copy()
    rows = []
    for r in sub.itertuples(index=False):
        bd, c6, sv = str(r.dt)[:10], str(r.c6).zfill(6), float(r.use_sc)
        ph = 0 if (int(r.buy_hhmm) == 925 or sv >= 102.0) else 1
        rows.append({
            "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
            "sid": "s_3to4", "score": sv, "thr": 90.0, "gap": sv - 90.0,
            "is_pass": bool(sv >= 90.0), "is_untrig": False,
            "net_ret_080": float(r.net_ret_080), "buy_hhmm": int(r.buy_hhmm),
            "tie_amt_bps": float(base["assets"]["bps_lu"].get((bd, c6), 0.0)),
            "rank_tuple": (ph, -sv, int(r.buy_hhmm), -float(getattr(r, "prio_tie", 0.0) or 0.0), c6),
        })
    out = _enrich_and_filter_a34(pd.DataFrame(rows), base, "s_3to4")
    return _filter_zdjk_fn(out, base)


def _build_4to5_pool(base: dict[str, Any]) -> pd.DataFrame:
    df = base["p45"].copy()
    sc = (df["base_sc"] - (df["f45_lhb_lh3"] + df["f45_left_obc_turn"] + 0.5 * df["f45_lhb_quant_sell"])).to_numpy(float)
    df["use_sc"] = sc
    m = df["dt"].astype(str).str[:10].between(LONG_LO, LONG_HI) & df["in_base_pool"].fillna(False) & df["can_buy"].fillna(False) & df["net_ret_080"].notna()
    rows = []
    for r in df.loc[m].itertuples(index=False):
        bd, c6, sv = str(r.dt)[:10], str(r.c6).zfill(6), float(r.use_sc)
        rows.append({
            "buy_date": bd, "sig_date": base["prev_all"].get(bd, ""), "code6": c6, "name": str(r.name),
            "sid": "s_4to5", "score": sv, "thr": 114.0, "gap": sv - 114.0,
            "is_pass": bool(sv >= 114.0), "is_untrig": False,
            "net_ret_080": float(r.net_ret_080), "buy_hhmm": int(r.buy_hhmm),
            "tie_amt_bps": float(base["assets"]["bps_lu"].get((bd, c6), 0.0)),
            "rank_tuple": (0, -sv, int(r.buy_hhmm), -float(base["assets"]["bps_lu"].get((bd, c6), 0.0)), c6),
        })
    out = _enrich_and_filter_a34(pd.DataFrame(rows), base, "s_4to5")
    return _filter_zdjk_fn(out, base)


def _build_shigh_pool(base: dict[str, Any]) -> pd.DataFrame:
    hv = base["sh_hv"].copy()
    km_raw, sc = jb2.eval_shigh_mask_and_score(hv, set())
    pass_cb = jb2.build_shigh_joint(base, set(), set(), "CB_thresh5_preW1", 0.0, 18.0)
    cb_keys = set(zip(pass_cb["buy_date"].astype(str).str[:10], pass_cb["code6"].astype(str).str.zfill(6)))
    op2 = hv["op2"].to_numpy(float)
    veto = (
        (op2 > 0.045) | (op2 < -0.065)
        | hv["s_reg"].fillna(False).to_numpy(bool) | hv["tox"].fillna(False).to_numpy(bool)
        | (hv["ex_reg5"].fillna(0).to_numpy(float) >= 2) | (hv["lh1"].fillna(0).to_numpy(float) >= 3)
        | hv["us_drop_veto"].fillna(False).to_numpy(bool) | hv["early_launch_veto"].fillna(False).to_numpy(bool)
        | (hv["d1_to"].to_numpy(float) > 35.0) | hv["zdjk_active"].fillna(False).to_numpy(bool)
        | (hv["reg_letter_10d"].fillna(0).to_numpy(float) > 0)
        | (hv["space_10d100_t1"].fillna(100.0).to_numpy(float) <= 0.0)
        | (hv["space_30d200_t1"].fillna(200.0).to_numpy(float) <= 18.0)
    )
    m = (
        hv["buy_date"].astype(str).str[:10].between(LONG_LO, LONG_HI)
        & hv["sim_ok"].fillna(False).to_numpy(bool) & (~veto)
        & (~hv["is_untrig"].fillna(False).to_numpy(bool)) & hv["net_ret_080"].notna().to_numpy(bool)
    )
    hv["use_sc"] = sc
    rows = []
    for r in hv.loc[m].itertuples(index=False):
        bd, c6, sv = str(r.buy_date)[:10], str(r.code6).zfill(6), float(r.use_sc)
        is_p = (bd, c6) in cb_keys
        if sv >= 88.0 and not is_p:
            continue  # CB paused passing day, exclude from active passing
        ph = 0 if (int(r.buy_hhmm) == 925 or sv >= 96.0) else 1
        rows.append({
            "buy_date": bd, "sig_date": str(r.d1)[:10], "code6": c6, "name": str(r.name),
            "sid": "s_high", "score": sv, "thr": 88.0, "gap": sv - 88.0,
            "is_pass": is_p, "is_untrig": False,
            "net_ret_080": float(r.net_ret_080), "buy_hhmm": int(r.buy_hhmm),
            "tie_amt_bps": float(r.tie_amt_bps),
            "rank_tuple": (ph, -sv, int(r.buy_hhmm), -float(r.tie_amt_bps), c6),
        })
    return _filter_zdjk_fn(pd.DataFrame(rows), base)


def _build_20cm_pools(ctx: dict[str, Any]) -> dict[str, pd.DataFrame]:
    base = ctx["base"]
    d25, p25 = base["d25_80"], ctx["pit"]["25"]
    out: dict[str, pd.DataFrame] = {}
    for sid in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        msid = (d25["sid"] == sid)
        sub = d25.loc[msid].copy().reset_index(drop=True)
        psub = p25.loc[msid].reset_index(drop=True)
        a_ok = (
            tbl.w1_ok_mask(sub)
            & (sub["space_10d100_t1"].fillna(100.0).to_numpy(float) > 0.0)
            & (sub["space_30d200_t1"].fillna(200.0).to_numpy(float) > 18.0)
        )
        if sid == "s_20cm_l4_v11":
            _, sc = jb3._eval_leg(sub, sid, True, {"L4_F05_sr", "L4_F08_yz20"})
            elig = (
                a_ok & sub["l4_open_ok"].fillna(True).to_numpy(bool)
                & (sub["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
                & (sub["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
                & (~sub["is_ov_veto"].fillna(False).to_numpy(bool))
                & (psub["t1_margin_elig"].to_numpy(float) > 0.5)
            )
            tb = np.zeros(len(sub), dtype=float)
        elif sid == "s_20cm_l2_inst":
            _, sc = jb3._eval_leg(sub, sid, True, {"L2_rk_slope"})
            elig = a_ok & (sub["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0)
            tb = np.where(sub["l2_tiebreak_hit"].fillna(False), 4.0, 0.0)
        else:
            _, sc = jb3._eval_leg(sub, sid, True, set())
            elig = a_ok & (sub["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0) & (~sub["is_ov_veto"].fillna(False).to_numpy(bool))
            tb = np.zeros(len(sub), dtype=float)

        m = sub["buy_date"].astype(str).str[:10].between(LONG_LO, LONG_HI) & elig & sub["net_ret"].notna().to_numpy(bool)
        sub["use_sc"], sub["use_tb"] = sc, tb
        rows = []
        for r in sub.loc[m].itertuples(index=False):
            bd, c6, sv = str(r.buy_date)[:10], str(r.code6).zfill(6), float(r.use_sc)
            rows.append({
                "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
                "sid": sid, "score": sv, "thr": 70.0, "gap": sv - 70.0,
                "is_pass": bool(sv >= 70.0), "is_untrig": False,
                "net_ret_080": float(r.net_ret), "buy_hhmm": int(r.buy_hhmm),
                "tie_amt_bps": float(r.tie_amt_bps),
                "rank_tuple": (0, -(sv + float(r.use_tb)), -float(r.tie_amt_bps), c6),
            })
        out[sid] = _filter_zdjk_fn(pd.DataFrame(rows), base)
    return out


def _build_extra_pools(base: dict[str, Any]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    # 1. s_abn12 (direct passing vs wider near-miss in abn12_m80)
    ab = base["abn12_m80"].copy()
    ab = ab[ab["buy_date"].astype(str).str[:10].between(LONG_LO, LONG_HI) & (~ab["zdjk_active"].fillna(False)) & (ab["reg_letter_10d"].fillna(0) == 0)].copy()
    ab_p = ab["open_ret"].between(-0.035, 0.035) & (ab["t1_real_turn_pct"] > 35.0) & (ab["t1_min_abn_space"] > 0.0) & (ab["t1_min_abn_space"] <= 12.0)
    rows_ab = []
    for is_p, r in zip(ab_p.tolist(), ab.itertuples(index=False)):
        bd, c6 = str(r.buy_date)[:10], str(r.code6).zfill(6)
        rt = float(r.t1_real_turn_pct) if pd.notna(r.t1_real_turn_pct) else 0.0
        rows_ab.append({
            "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
            "sid": "s_abn12", "score": rt, "thr": 35.0, "gap": rt - 35.0,
            "is_pass": bool(is_p), "is_untrig": False,
            "net_ret_080": float(r.net_ret_080), "buy_hhmm": int(r.buy_hhmm),
            "tie_amt_bps": float(r.tie_amt_bps),
            "rank_tuple": (0, -rt, -float(r.tie_amt_bps), c6),
        })
    out["s_abn12"] = _filter_zdjk_fn(pd.DataFrame(rows_ab), base)

    # 2. s_5ban & s_duli_20cm from s41_enriched_with_abn.pkl
    enr_p = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine/_cache/s41_enriched_with_abn.pkl"
    enr = pickle.load(open(enr_p, "rb"))
    amt_map = base["raw_pit"]["mkt_amt_t"]

    d5 = enr["df_5b"].copy()
    d5 = d5[d5["buy_date"].astype(str).str[:10].between("2026-07-01", LONG_HI)].copy()
    d5 = d5[(~d5["zdjk_active"].fillna(False)) & (d5["reg_letter_10d"].fillna(0) == 0) & (d5["space_10d100_t1"].fillna(100.0) > 0.0) & (d5["space_30d200_t1"].fillna(200.0) > 18.0)].copy()
    d5_amt = d5["sig_date"].astype(str).str[:10].map(amt_map).fillna(0.0)
    d5_p = d5["actionable_sz_avoid_sw"].fillna(False) & (d5_amt < 2.2)
    rows_5 = []
    for is_p, r in zip(d5_p.tolist(), d5.itertuples(index=False)):
        bd, c6, sc = str(r.buy_date)[:10], str(r.code6).zfill(6), float(r.sig_streak)
        rows_5.append({
            "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
            "sid": "s_5ban", "score": sc, "thr": 5.0, "gap": 0.0 if is_p else -1.0,
            "is_pass": bool(is_p), "is_untrig": False,
            "net_ret_080": float(r.net_ret_080), "buy_hhmm": 925,
            "tie_amt_bps": float(base["assets"]["bps_lu"].get((bd, c6), 0.0)),
            "rank_tuple": (0, -sc, -float(base["assets"]["bps_lu"].get((bd, c6), 0.0)), c6),
        })
    out["s_5ban"] = _filter_zdjk_fn(pd.DataFrame(rows_5), base)

    dd = enr["df_d20"].copy()
    dd = dd[dd["buy_date"].astype(str).str[:10].between("2026-07-01", LONG_HI)].copy()
    dd = dd[(~dd["zdjk_active"].fillna(False)) & (dd["reg_letter_10d"].fillna(0) == 0) & (dd["space_10d100_t1"].fillna(100.0) > 0.0) & (dd["space_30d200_t1"].fillna(200.0) > 18.0)].copy()
    rows_d = []
    for r in dd.itertuples(index=False):
        bd, c6, sc = str(r.buy_date)[:10], str(r.code6).zfill(6), float(r.rank_score)
        is_p = bool(r.l6b_switch_on)
        rows_d.append({
            "buy_date": bd, "sig_date": str(r.sig_date)[:10], "code6": c6, "name": str(r.name),
            "sid": "s_duli_20cm", "score": sc, "thr": 0.0, "gap": 0.0 if is_p else -1.0,
            "is_pass": is_p, "is_untrig": False,
            "net_ret_080": float(r.net_ret_080), "buy_hhmm": 925,
            "tie_amt_bps": float(base["assets"]["bps_lu"].get((bd, c6), 0.0)),
            "rank_tuple": (0, -sc, -float(base["assets"]["bps_lu"].get((bd, c6), 0.0)), c6),
        })
    out["s_duli_20cm"] = _filter_zdjk_fn(pd.DataFrame(rows_d), base)
    return out


def build_all_pools_long(ctx: dict[str, Any], tgb: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Build TGB-annotated passing + near-threshold pools for all 11 strategies in Long Window."""
    base = ctx["base"]
    pa = base["prev_all"]
    raw_pools = {
        "s_1to2": _build_1to2_pool(base),
        "s_2to3": _build_2to3_pool(base),
        "s_3to4": _build_3to4_pool(base),
        "s_4to5": _build_4to5_pool(base),
        "s_high": _build_shigh_pool(base),
        **_build_20cm_pools(ctx),
        **_build_extra_pools(base),
    }
    return {sid: attach_tgb_cols(df, tgb, pa) for sid, df in raw_pools.items()}
