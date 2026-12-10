#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_a3_builder.py — Exact S4.4 M2_Hist9S & M3_Live2Y pool builders for L1/L2/L4/3to4/2to3/1to2."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _a3_common as ac  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
import _q32_helpers as qh  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
import step3_q32_l2_abear_and_b2_agri as q32  # noqa: E402


def build_2124_20cm_custom(
    comp: dict[str, Any], fee: float, lo_dt: str = "2021-11-16",
    l1_delta_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    l1_thr: float = 70.0,
    l2_delta_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    l4_delta_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> pd.DataFrame:
    pack, assets = comp["pack"], comp["assets"]
    d20, mr, si = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
    l4 = pack["l4"][pack["l4"]["dt"] < "2025-01-01"].copy().reset_index(drop=True)
    l2_all = qh.attach_l2_seesaw_5y(pack["l2"])
    l2 = l2_all[l2_all["dt"] < "2025-01-01"].copy().reset_index(drop=True)
    l1 = pack["l1"][pack["l1"]["dt"] < "2025-01-01"].copy().reset_index(drop=True)

    sc4 = l4["old_score_uni"].to_numpy(float) - l4["b1_pen"].fillna(0.0).to_numpy(float)
    if l4_delta_fn is not None:
        sc4 = sc4 + l4_delta_fn(l4)
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    sc2_raw, _, km2 = qh.compute_l2_live_5y(l2, w_us_bear=0.0, use_seesaw=True)
    sc2 = qh.apply_l2_c2_yield(l2, sc2_raw)
    if l2_delta_fn is not None:
        sc2 = sc2 + l2_delta_fn(l2)
    sc1 = l1["old_score_uni"].to_numpy(float)
    if l1_delta_fn is not None:
        sc1 = sc1 + l1_delta_fn(l1)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool)

    def _mk(df_s: pd.DataFrame, sc_a: np.ndarray, km_a: np.ndarray, sid: str, tier: str, em: str, thr: float) -> pd.DataFrame:
        dt_s = df_s["dt"].astype(str).str[:10]
        m = km_a & (sc_a >= thr) & (dt_s >= lo_dt) & (dt_s <= "2024-12-31")
        sub = df_s.loc[m].copy().reset_index(drop=True)
        if sub.empty:
            return pd.DataFrame()
        sub["score_new"] = sc_a[m]
        recs = []
        for r in sub.itertuples(index=False):
            bd, c6 = str(r.dt)[:10], str(r.c6).zfill(6)
            dc = d20.get(c6)
            if dc is None or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            if em == "v11_4b":
                ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
                br, is_b2 = ex["branch"], ex["is_b2"]
            elif em == "simp_exit":
                pc = float(dc["close"][b0 - 1]) if b0 > 0 else float(dc["open"][b0])
                opr = float(dc["open"][b0]) / pc - 1.0 if pc > 0 else 0.0
                if -0.10 <= opr <= -0.03:
                    ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
                    br, is_b2 = ex["branch"], ex["is_b2"]
                else:
                    ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                    br, is_b2 = "Simple2", False
            else:
                ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                br, is_b2 = "Simple2", False
            if not np.isfinite(ex["net_ret"]):
                continue
            recs.append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": str(ex["exit_date"])[:10],
                "exit_hhmm": int(ex["exit_hhmm"]), "code6": c6, "name": str(r.name),
                "sid": sid, "strategy": sid.replace("s_", ""), "tier": tier, "leg": tier,
                "score": float(r.score_new), "net_ret": float(ex["net_ret"]), "is_untrig": False,
                "mtm_pairs_json": json.dumps(ex["mtm"]), "tie_amt_bps": float(getattr(r, "tie_bps", 0.0) or 0.0),
                "v11_branch": br, "is_b2_multiday": bool(is_b2), "d1_is_zt": bool(dc["is_zt"][b0]),
                "sig_date": str(r.sig_date)[:10], "sw2_max_stk": getattr(r, "sw2_max_stk", np.nan),
                "space_10d100_t1": getattr(r, "space_10d100_t1", np.nan), "space_30d200_t1": getattr(r, "space_30d200_t1", np.nan),
                "reg_letter_10d": getattr(r, "reg_letter_10d", 0.0), "zdjk_active": False,
                "mkt_ice_3d_max": getattr(r, "mkt_ice_3d_max", 0),
                "l2_c2_yield_elig": False, "c2_yield_pen": 0.0, "l2_tiebreak_bonus": 0.0,
            })
        return pd.DataFrame(recs)

    return pd.concat([
        _mk(l4, sc4, km4, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b", 70.0),
        _mk(l2, sc2, km2, "s_20cm_l2_inst", "L2_Inst", "simple2", 70.0),
        _mk(l1, sc1, km1, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit", l1_thr),
    ], ignore_index=True)


def build_2526_20cm_custom(
    comp: dict[str, Any], fm: str,
    l1_delta_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    l1_thr: float = 70.0,
    l2_delta_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    l4_delta_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> pd.DataFrame:
    d = comp["w3a"]["modes"]["kpl_zsxq_fixed"]["d30" if fm == "030" else "d80"].copy()
    d = q32._adj_l2_abear(d, 0.0, 0.0, comp["pre_c2_lu"]).copy()
    sc = d["score"].astype(float).to_numpy(copy=True)
    st = d["sid"].astype(str).to_numpy()
    is_l1, is_l2, is_l4 = (st == "s_20cm_l1_lowopen"), (st == "s_20cm_l2_inst"), (st == "s_20cm_l4_v11")
    if l1_delta_fn is not None and is_l1.any():
        sc[is_l1] = sc[is_l1] + l1_delta_fn(d.loc[is_l1].copy().reset_index(drop=True))
    if l2_delta_fn is not None and is_l2.any():
        sc[is_l2] = sc[is_l2] + l2_delta_fn(d.loc[is_l2].copy().reset_index(drop=True))
    if l4_delta_fn is not None and is_l4.any():
        sc[is_l4] = sc[is_l4] + l4_delta_fn(d.loc[is_l4].copy().reset_index(drop=True))
    d["score"] = sc
    keep = np.where(is_l1, sc >= l1_thr, sc >= 70.0)
    keep &= ~((is_l1 | is_l4) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0))
    sub = d[keep].copy()
    if sub.empty:
        return sub
    sub = sub[~h7.build_filter_mask(sub, wb.W1_RULES, True)].copy()
    if sub.empty:
        return sub
    m_c2y = (sub["sid"] == "s_20cm_l2_inst") & sub["l2_c2_yield_elig"].eq(True) & (sub["c2_yield_pen"] == 0.0)
    if m_c2y.any():
        sub.loc[m_c2y, "score"] = np.maximum(70.01, sub.loc[m_c2y, "score"] - 5.0)
    sub["_ls"] = sub["score"] + np.where(sub["sid"] == "s_20cm_l2_inst", sub["l2_tiebreak_bonus"].fillna(0.0), 0.0)
    return (
        sub.sort_values(["buy_date", "sid", "_ls", "tie_amt_bps"], ascending=[True, True, False, False], kind="mergesort")
        .drop_duplicates(["buy_date", "sid"], keep="first")
        .drop(columns=["_ls"])
        .reset_index(drop=True)
    )


def build_3to4_custom(
    comp: dict[str, Any], d34: dict[str, Any], s42: dict[str, Any], prev_all: dict[str, str], ice_3d_max: dict[str, int],
    delta_fn: Callable[[pd.DataFrame], np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = d34["df_all"].copy()
    sc = df["base_sc"].to_numpy(float) - df["f_T17_to_out"].to_numpy(float) + delta_fn(df)
    ev = s1.eval_3to4_variant(d34, s42, sc, 90.0, True)
    pk = ev["_picked"]
    ref30, ref80 = sh2a.build_ref_lookups(comp["pack"]["d30_9"]), sh2a.build_ref_lookups(comp["pack"]["d80_9"])
    bps_lu = comp["assets"]["bps_lu"]
    out30, out80 = [], []
    for r in pk.to_dict("records"):
        bd, c6, sc_v = str(r["dt"])[:10], str(r["c6"]).zfill(6), float(r["_sc_use"])
        k = ("s_3to4", bd, c6, False)
        if k in ref30:
            out30.append({**ref30[k], "score": sc_v, "tier": sh2a.assign_tier("3to4", sc_v), "_has_abn": True})
            out80.append({**ref80[k], "score": sc_v, "tier": sh2a.assign_tier("3to4", sc_v), "_has_abn": True})
        else:
            p30 = r["mtm_pairs_030"]
            r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
            rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
            p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
            base = {
                "buy_date": bd, "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                "exit_hhmm": int(r["exit_hhmm"]), "code6": c6, "name": str(r["name"]),
                "strategy": "3to4", "sid": "s_3to4", "tier": sh2a.assign_tier("3to4", sc_v), "score": sc_v,
                "is_untrig": False, "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)), "open_pct": float(r.get("open_pct", 0.0)),
                "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True,
            }
            out30.append({**base, "net_ret": r30, "mtm_pairs_json": json.dumps(p30)})
            out80.append({**base, "net_ret": r80, "mtm_pairs_json": json.dumps(p80)})
    pe34_fake_ut = {(str(r.dt)[:10], str(r.c6).zfill(6)) for r in df[(df["sim_src"] == "pe34") & (~df["can_buy"])].itertuples(index=False)}
    pk_dts = set(pk["dt"].astype(str)) if not pk.empty else set()
    m_ut = df["bmask"].to_numpy(bool) & (~df["can_buy"].to_numpy(bool)) & (sc >= 90.0)
    for idx in np.flatnonzero(m_ut):
        rr = df.iloc[idx]
        bd, c6, sc_v = str(rr["dt"])[:10], str(rr["c6"]).zfill(6), float(sc[idx])
        if (bd, c6) in pe34_fake_ut:
            continue
        k = ("s_3to4", bd, c6, True)
        if k in ref30:
            out30.append({**ref30[k], "score": sc_v, "tier": sh2a.assign_tier("3to4", sc_v), "_has_abn": True})
            out80.append({**ref80[k], "score": sc_v, "tier": sh2a.assign_tier("3to4", sc_v), "_has_abn": True})
        elif bd >= "2025-01-01" and bd not in pk_dts:
            rec = {"buy_date": bd, "buy_hhmm": 935, "exit_date": bd, "exit_hhmm": 1030, "code6": c6, "name": str(rr["name"]),
                   "strategy": "3to4", "sid": "s_3to4", "tier": sh2a.assign_tier("3to4", sc_v), "score": sc_v, "is_untrig": True,
                   "tie_amt_bps": float(bps_lu.get((bd, c6), 0.0)), "open_pct": float(rr.get("open_pct", 0.0)), "net_ret": 0.0,
                   "mtm_pairs_json": "[]", "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True}
            out30.append(rec); out80.append(rec)
    abn_c: dict = {}
    o30 = pd.DataFrame(sh2a._enrich_new_rows(out30, prev_all, comp["dm"], abn_c))
    o80 = pd.DataFrame(sh2a._enrich_new_rows(out80, prev_all, comp["dm"], abn_c))
    enr = pa.enrich_missing_pit_features([o30, o80], prev_all, ice_3d_max)
    return enr[0], enr[1]


def build_2to3_custom(
    comp: dict[str, Any], d23: dict[str, Any], s42: dict[str, Any], p_trib: dict[str, Any],
    prev_all: dict[str, str], ice_3d_max: dict[str, int],
    delta_h_fn: Callable[[pd.DataFrame], np.ndarray], delta_t_fn: Callable[[pd.DataFrame], np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    h2, t2 = d23["df_h"], d23["df_tf"]
    sc_h0, sc_t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
    dh, dt_ = delta_h_fn(h2), delta_t_fn(t2)
    sc_hv, sc_tv = sc_h0 + dh, sc_t0 + dt_
    ev_b = s1.eval_2to3_variant(d23, s42, None, p_trib, pd.DataFrame(), sc_h0, sc_t0, 15)
    ev_v = s1.eval_2to3_variant(d23, s42, None, p_trib, pd.DataFrame(), sc_hv, sc_tv, 15)
    pk_b, pk_v = ev_b["_picked"], ev_v["_picked"]
    bk = {(str(r.dt)[:10], str(r.c6).zfill(6)) for r in pk_b.itertuples(index=False)}
    vk_rows = {(str(r["dt"])[:10], str(r["c6"]).zfill(6)): r for r in pk_v.to_dict("records")}
    adds = set(vk_rows) - bk
    drops = set() if (np.all(dh >= 0) and np.all(dt_ >= 0)) else (bk - set(vk_rows))
    bps_lu = comp["assets"]["bps_lu"]

    def _patch(base_df: pd.DataFrame, fm: str) -> pd.DataFrame:
        sub = base_df[base_df["sid"] == "s_2to3"].copy()
        keep_m = ~sub.apply(lambda r: (not bool(r["is_untrig"])) and ((str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in drops), axis=1)
        out = sub.loc[keep_m].to_dict("records")
        for rec in out:
            k = (str(rec["buy_date"])[:10], str(rec["code6"]).zfill(6))
            if k in vk_rows:
                sc_v = float(vk_rows[k]["_sc_use"])
                rec["score"], rec["tier"] = sc_v, sh2a.assign_tier("2to3", sc_v)
        new_rows = []
        for k in sorted(adds):
            r = vk_rows[k]
            p30 = r["mtm_pairs_030"]
            r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
            rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
            p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
            sc_v = float(r["_sc_use"])
            base_r = {
                "buy_date": k[0], "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                "exit_hhmm": int(r["exit_hhmm"]), "code6": k[1], "name": str(r["name"]),
                "strategy": "2to3", "sid": "s_2to3", "tier": sh2a.assign_tier("2to3", sc_v), "score": sc_v,
                "is_untrig": False, "tie_amt_bps": float(bps_lu.get(k, 0.0)), "open_pct": 0.0,
                "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0,
                "_needs_abn": True, "_need_sv20": True,
                "net_ret": r30 if fm == "030" else r80, "mtm_pairs_json": json.dumps(p30 if fm == "030" else p80),
            }
            new_rows.append(base_r)
        if new_rows:
            new_df = pd.DataFrame(sh2a._enrich_new_rows(new_rows, prev_all, comp["dm"], {}))
            new_df = pa.enrich_missing_pit_features([new_df], prev_all, ice_3d_max)[0]
            return pd.concat([pd.DataFrame(out), new_df], ignore_index=True)
        return pd.DataFrame(out)

    return _patch(comp["pack"]["d30_9"], "030"), _patch(comp["pack"]["d80_9"], "080")


def build_1to2_custom(
    comp: dict[str, Any], d12: dict[str, Any], s42: dict[str, Any], p_trib: dict[str, Any],
    tf30_12: dict, tf80_12: dict, prev_all: dict[str, str], ice_3d_max: dict[str, int],
    delta_h_fn: Callable[[pd.DataFrame], np.ndarray], delta_t_fn: Callable[[pd.DataFrame], np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hf, tf = d12["df_h"], d12["df_tf"]
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)
    dh, dt_ = delta_h_fn(hf), delta_t_fn(tf)
    sc_hv, nt3_hv = sc_h0 + dh, nt3_h0 + dh
    sc_tv, nt3_tv = sc_t0 + dt_, nt3_t0 + dt_

    ev_b = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
    ev_v = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_hv, sp_h0, nt3_hv, sc_tv, sp_t0, nt3_tv)
    pk_b, pk_v = ev_b["_picked"], ev_v["_picked"]
    bk = {(str(r.dt)[:10], str(r.c6).zfill(6)) for r in pk_b.itertuples(index=False)}
    vk_rows = {(str(r["dt"])[:10], str(r["c6"]).zfill(6)): r for r in pk_v.to_dict("records")}
    adds = set(vk_rows) - bk
    drops = set() if (np.all(dh >= 0) and np.all(dt_ >= 0)) else (bk - set(vk_rows))
    sc_lu = {(str(d)[:10], str(c).zfill(6)): float(s) for d, c, s in zip(hf["d2_dt"], hf["c6"], sc_hv)}
    sc_lu.update({(str(d)[:10], str(c).zfill(6)): float(s) for d, c, s in zip(tf["dt"], tf["c6"], sc_tv)})
    bps_lu = comp["assets"]["bps_lu"]

    def _patch(base_df: pd.DataFrame, fm: str) -> pd.DataFrame:
        sub = base_df[base_df["sid"] == "s_1to2"].copy()
        keep_m = ~sub.apply(lambda r: (not bool(r["is_untrig"])) and ((str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in drops), axis=1)
        out = sub.loc[keep_m].to_dict("records")
        have = {(str(rec["buy_date"])[:10], str(rec["code6"]).zfill(6)) for rec in out if not bool(rec["is_untrig"])}
        for rec in out:
            k = (str(rec["buy_date"])[:10], str(rec["code6"]).zfill(6))
            if k in vk_rows and not bool(rec["is_untrig"]):
                sc_v = float(vk_rows[k]["_sc_use"])
                rec["score"], rec["tier"] = sc_v, sh2a.assign_tier("1to2", sc_v)
            elif k in sc_lu:
                rec["score"], rec["tier"] = sc_lu[k], sh2a.assign_tier("1to2", sc_lu[k])
        new_rows = []
        for k in sorted(adds - have):
            r = vk_rows[k]
            p30 = r["mtm_pairs_030"]
            r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
            rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
            p80 = [[p[0], p[1] * rat if i == len(p30) - 1 else p[1]] for i, p in enumerate(p30)]
            sc_v = float(r["_sc_use"])
            new_rows.append({
                "buy_date": k[0], "buy_hhmm": int(r["buy_hhmm"]), "exit_date": str(r["exit_dt"])[:10],
                "exit_hhmm": int(r["exit_hhmm"]), "code6": k[1], "name": str(r["name"]),
                "strategy": "1to2", "sid": "s_1to2", "tier": sh2a.assign_tier("1to2", sc_v), "score": sc_v,
                "is_untrig": False, "tie_amt_bps": float(bps_lu.get(k, 0.0)), "open_pct": float(r.get("open_pct", 0.0)),
                "sv_org_60d": 0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0, "_needs_abn": True,
                "net_ret": r30 if fm == "030" else r80, "mtm_pairs_json": json.dumps(p30 if fm == "030" else p80),
            })
        if new_rows:
            new_df = pd.DataFrame(sh2a._enrich_new_rows(new_rows, prev_all, comp["dm"], {}))
            new_df = pa.enrich_missing_pit_features([new_df], prev_all, ice_3d_max)[0]
            return pd.concat([pd.DataFrame(out), new_df], ignore_index=True)
        return pd.DataFrame(out)

    return _patch(comp["pack"]["d30_9"], "030"), _patch(comp["pack"]["d80_9"], "080")
