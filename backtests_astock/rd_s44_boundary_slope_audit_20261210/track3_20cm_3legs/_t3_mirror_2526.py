#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_mirror_2526.py — Extended 2025-2026 live-mirror collector with atomic scores & relaxed gates."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

import _t3_common as tc  # noqa: E402
import _t3_score_atoms as sa  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _w3a_live_mirror as lm  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import fast_20cm_ranglu_today as f20  # noqa: E402


def _base_abn_ok(r: Any, allow_tox: bool) -> tuple[bool, int]:
    reg_let = int(r.reg_letter_10d or 0)
    halt = bool(r.halt_10d)
    tox = allow_tox and bool(r.tox_90d)
    return (reg_let == 0) and (not halt) and (not tox), reg_let


def collect_2526_extended(
    stores: dict[str, Any],
    c1k_dist_map: dict[str, float],
    assets: dict[str, Any],
    dm: pd.DataFrame,
    abn_full: pd.DataFrame,
    h6_full: pd.DataFrame,
    dt5: pd.DataFrame,
    w3a_d80: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect 2025-02-13..2026-12-03 L4/L2/L1 rows with all atoms, relaxing ov_veto, open_ret(L4), C2(L2)."""
    all_dts = stores["all_dts"]
    prev_m = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    bds = [d for d in all_dts if "2025-02-13" <= d <= "2026-12-03"]
    tier_map = {"s_20cm_l4_v11": "L4_V11_DeepOpen", "s_20cm_l2_inst": "L2_Inst", "s_20cm_l1_lowopen": "L1_LowOpen"}
    rows: list[dict[str, Any]] = []

    for bd in bds:
        sd = prev_m[bd]
        ctx = lm.build_ctx_for_day(stores, sd, bd, mode="kpl_zsxq_fixed")
        cand_df = ctx["cand_df"]
        mkt_amt = float(ctx["prev_mkt_amt_yi"])
        ov_set = ctx.get("overseas_chain_set") or set()
        c1k_dist = float(c1k_dist_map.get(sd, 0.0))
        c1k_lt = bool(ctx.get("csi1000_lt_ma20"))
        sf_sd = stores["sf_by_dt"][sd]
        amt_lu = dict(zip(sf_sd["code6"], sf_sd["amt_yi"].astype(float)))
        # Note stores sf_by_dt doesn't carry turn_pct; load turn_pct separately in step0
        for r in cand_df.itertuples(index=False):
            c6 = str(r.c6)
            qf = f20._extract_quote_fields(c6, float(r.close or 0.0), ctx)
            if not qf["has_live"] or qf["is_yizi_open"]:
                continue
            op = float(qf["open_ret"])
            tie_bps = round(float(r.amt_yi or 0.0) / mkt_amt * 10000.0, 4)
            is_ov = c6 in ov_set
            ov_veto = bool(c1k_lt and is_ov)
            common = {
                "buy_date": bd, "sig_date": sd, "code6": c6, "name": str(r.name or c6),
                "open_ret": op, "open_pct": round(op * 100.0, 4), "tie_amt_bps": tie_bps,
                "plate": str(r.kpl_plate or ""), "prev_amt_yi": float(amt_lu.get(c6, r.amt_yi or 0.0)),
                "is_overseas": is_ov, "c1k_dist_ma20": c1k_dist, "is_ov_veto": ov_veto,
                "mkt_ice_raw": 0,
            }
            # 1) L4
            if bool(r.is_zt) and int(r.streak or 0) == 1 and (not bool(r.is_yizi)):
                ab_ok, _ = _base_abn_ok(r, True)
                if ab_ok and (not ctx["halt_ge16"]) and float(r.amt_yi or 0.0) >= 1.0 and int(r.listed_days or 0) > 10 and (-0.15 <= op <= 0.05):
                    at4 = sa.atomize_l4_row(r, qf, ctx)
                    if not at4["b2_veto"]:
                        rows.append({
                            **common, **at4,
                            "sid": "s_20cm_l4_v11", "strategy": "20cm_l4_v11", "tier": tier_map["s_20cm_l4_v11"], "leg": tier_map["s_20cm_l4_v11"],
                            "score": at4["score_uni"], "l4_open_ok": (-0.10 <= op <= -0.03),
                            "gates_ok_w3a": (not ov_veto) and (-0.10 <= op <= -0.03),
                            "l2_c2_yield_elig": False, "c2_yield_pen": 0.0, "l2_tiebreak_bonus": 0.0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0,
                        })
            # 2) L2
            inst = float(r.lhb_inst_net_yi or 0.0) if pd.notna(r.lhb_inst_net_yi) else 0.0
            if bool(r.is_zt) and inst >= 0.80:
                ab_ok, _ = _base_abn_ok(r, False)
                if ab_ok and int(r.listed_days or 0) > 20:
                    att = (ctx.get("l2_att_map") or {}).get(c6) or {}
                    f_same, hn_chg, brok = float(att.get("fund_same_chg", 0.0)), float(att.get("hn_chg_pct", 0.0)), int(att.get("brok_orgs90", 0.0))
                    at2 = sa.atomize_l2_row(r, qf, ctx)
                    sc2_u = at2["score_pre_c2"]
                    c2_elig = (hn_chg >= 10.0) or (brok >= 2)
                    c2_pen = 0.0
                    if (f_same < 8.0) and (sc2_u >= 70.0) and c2_elig:
                        sc2_u = round(max(70.01, sc2_u - 5.0), 4)
                        c2_pen = -5.0
                    zov = (ctx.get("zsxq_overlay_map") or {}).get(c6) or {}
                    tb = 4.0 if ((f_same < 8.0) and (sc2_u >= 70.0) and bool(zov.get("l2_tiebreak_hit"))) else 0.0
                    rows.append({
                        **common, **at2,
                        "sid": "s_20cm_l2_inst", "strategy": "20cm_l2_inst", "tier": tier_map["s_20cm_l2_inst"], "leg": tier_map["s_20cm_l2_inst"],
                        "score": sc2_u, "l4_open_ok": True,
                        "gates_ok_w3a": (f_same < 8.0),
                        "l2_c2_yield_elig": bool(c2_elig), "c2_yield_pen": float(c2_pen), "l2_tiebreak_bonus": float(tb),
                        "l2_tiebreak_hit": bool(zov.get("l2_tiebreak_hit")),
                        "fund_same_chg": round(f_same, 1), "hn_chg_pct": round(hn_chg, 2), "brok_orgs90": brok,
                    })
            # 3) L1
            cb = (ctx.get("cb_10_by_plate") or {}).get(str(r.kpl_plate or "")) or {}
            d10_st = float(cb.get("d10_max_streak") or 0.0)
            kpl_hit = bool(r.kpl_plate and ctx["plate_180_cnt"].get(str(r.kpl_plate), 0) > 0)
            el_a = (int(r.streak or 0) == 1) and bool(r.is_zt) and (not bool(r.is_yizi))
            el_b = kpl_hit and (d10_st >= 2.0) and (not bool(r.is_zt))
            if el_a or el_b:
                ab_ok, _ = _base_abn_ok(r, True)
                if ab_ok and float(r.amt_yi or 0.0) >= 1.0 and int(r.listed_days or 0) > 10:
                    at1 = sa.atomize_l1_row(r, qf, ctx, el_a, el_b)
                    rows.append({
                        **common, **at1,
                        "sid": "s_20cm_l1_lowopen", "strategy": "20cm_l1_lowopen", "tier": tier_map["s_20cm_l1_lowopen"], "leg": tier_map["s_20cm_l1_lowopen"],
                        "score": at1["score_uni"], "l4_open_ok": True,
                        "gates_ok_w3a": (not ov_veto),
                        "l2_c2_yield_elig": False, "c2_yield_pen": 0.0, "l2_tiebreak_bonus": 0.0, "fund_same_chg": 0.0, "hn_chg_pct": 0.0, "brok_orgs90": 0.0,
                    })
    df = pd.DataFrame(rows)
    return _attach_exits_and_meta(df, assets, dm, abn_full, h6_full, dt5, w3a_d80)


def _attach_exits_and_meta(
    df: pd.DataFrame,
    assets: dict[str, Any],
    dm: pd.DataFrame,
    abn_full: pd.DataFrame,
    h6_full: pd.DataFrame,
    dt5: pd.DataFrame,
    w3a_d80: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import pyarrow.parquet as pq
    import _wave1c_lib as wlib
    import h6_mainline_height_and_guba_surge as h6m

    d20, mr, si = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
    ex_cache: dict[tuple[str, str, str, float], dict[str, Any]] = {}
    recs30, recs80 = [], []
    for r in df.itertuples(index=False):
        bd, c6, sid, op = str(r.buy_date), str(r.code6), str(r.sid), float(r.open_ret)
        dc = d20.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        b0 = dc["d2i"][bd]
        emode = "v11" if (sid == "s_20cm_l4_v11" or (sid == "s_20cm_l1_lowopen" and -0.10 <= op <= -0.03)) else "simp2"
        base_d = r._asdict()
        base_d["buy_hhmm"] = 925
        base_d["is_untrig"] = False
        base_d["d1_is_zt"] = bool(dc["is_zt"][b0])
        for fee, out_l in [(0.0030, recs30), (0.0080, recs80)]:
            ck = (bd, c6, emode, fee)
            if ck not in ex_cache:
                if emode == "v11":
                    ex_cache[ck] = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=fee)
                else:
                    ex_cache[ck] = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=fee, entry_type="open")
                    ex_cache[ck]["branch"] = "Simple2"
                    ex_cache[ck]["is_b2"] = False
            ex = ex_cache[ck]
            if not np.isfinite(ex["net_ret"]):
                continue
            out_l.append({
                **base_d, "exit_date": str(ex["exit_date"])[:10], "exit_hhmm": int(ex["exit_hhmm"]),
                "net_ret": float(ex["net_ret"]), "mtm_pairs_json": json.dumps(ex["mtm"]),
                "v11_branch": ex["branch"], "is_b2_multiday": bool(ex["is_b2"]),
            })
    d30, d80 = pd.DataFrame(recs30), pd.DataFrame(recs80)
    all_p = set(zip(d80["sig_date"].astype(str), d80["code6"].astype(str)))
    have_a = set(zip(abn_full["sig_date"].astype(str).str[:10], abn_full["code6"].astype(str).str.zfill(6)))
    have_h = set(zip(h6_full["sig_date"].astype(str).str[:10], h6_full["code6"].astype(str).str.zfill(6)))
    miss_a, miss_h = sorted(all_p - have_a), sorted(all_p - have_h)
    if miss_a:
        abn_full = pd.concat([abn_full, wlib.compute_pit_abn_for_pairs(miss_a)], ignore_index=True)
    if miss_h:
        all_dts = sorted(dm["date"].astype(str).str[:10].unique().tolist())
        h6_full = pd.concat([h6_full, h6m.attach_h6a_sector_height(pd.DataFrame(miss_h, columns=["sig_date", "code6"]), all_dts)], ignore_index=True)
    abn_m = abn_full.rename(columns={"sig_date": "_sd", "code6": "_c6"}).drop_duplicates(["_sd", "_c6"])
    h6_m = h6_full.rename(columns={"sig_date": "_sd", "code6": "_c6"}).drop_duplicates(["_sd", "_c6"])[["_sd", "_c6", "sw2", "sw2_max_r20", "sw2_max_stk", "sw2_peer_stk", "sec_max_stk"]]
    dm_m = dm[["date", "mkt_ice_3d_max"]].rename(columns={"date": "_sd"}).drop_duplicates("_sd")
    dt_m = dt5[["date", "t1_wave2_dt"]].rename(columns={"date": "_sd"}).drop_duplicates("_sd")
    sfc_t = pq.read_table(tc.SFC_PQ, columns=["date", "code6", "turn_pct"], filters=[("date", ">=", "2025-02-01"), ("code6", "in", sorted({c for _, c in all_p}))]).to_pandas()
    sfc_t["_sd"] = sfc_t["date"].astype(str).str[:10]; sfc_t["_c6"] = sfc_t["code6"].astype(str).str.zfill(6)
    sfc_t = sfc_t.rename(columns={"turn_pct": "prev_turn_pct"})[["_sd", "_c6", "prev_turn_pct"]].drop_duplicates(["_sd", "_c6"])
    l4_p = [(str(r.sig_date)[:10], str(r.code6).zfill(6)) for r in d80[d80["sid"] == "s_20cm_l4_v11"].itertuples(index=False)]
    b1_det = tc.compute_b1_details(l4_p)
    b1_df = pd.DataFrame([{"_sd": k[0], "_c6": k[1], "b1_180": v["b1_180"], "b1_120": v["b1_120"], "b1_60": v["b1_60"], "b1_min_age": v["b1_min_age"], "b1_decay": v["b1_decay"]} for k, v in b1_det.items()])

    out_p = []
    for d in (d30, d80):
        d["_sd"] = d["sig_date"].astype(str).str[:10]; d["_c6"] = d["code6"].astype(str).str.zfill(6)
        d = d.merge(abn_m, on=["_sd", "_c6"], how="left").merge(h6_m, on=["_sd", "_c6"], how="left").merge(dm_m, on="_sd", how="left").merge(dt_m, on="_sd", how="left").merge(sfc_t, on=["_sd", "_c6"], how="left")
        if not b1_df.empty:
            d = d.merge(b1_df, on=["_sd", "_c6"], how="left")
        out_p.append(d.drop(columns=["_sd", "_c6"]))

    # Parity check against w3a_d80 (note t3 applies w_us_bear=0 and C2 -5 yield directly without pre_c2_lu double-add bug)
    chk = out_p[1][out_p[1]["gates_ok_w3a"]].copy()
    m = chk.merge(w3a_d80[["buy_date", "sid", "code6", "score", "net_ret", "c2_yield_pen", "l2_c2_yield_elig", "us_bear_sev"]], on=["buy_date", "sid", "code6"], suffixes=("_t3", "_w3"))
    assert len(chk) == len(w3a_d80) and len(m) == len(w3a_d80), f"Parity row mismatch: {len(chk)} vs {len(w3a_d80)} (merged {len(m)})"
    assert float(np.max(np.abs(m["net_ret_t3"] - m["net_ret_w3"]))) < 1e-5, "Ret parity failed"
    sc_diff = np.abs(m["score_t3"] - m["score_w3"])
    c2_diff = (m["sid"] == "s_20cm_l2_inst") & ((m["c2_yield_pen_t3"] != m["c2_yield_pen_w3"]) | (m["l2_c2_yield_elig_w3"].eq(True) & (m["us_bear_sev"] > 0)))
    bad = m[(sc_diff >= 1e-3) & (~c2_diff)]
    assert bad.empty, f"Unexpected score parity diff on {len(bad)} rows:\n{bad[['buy_date','sid','code6','score_t3','score_w3']].head(10)}"
    return out_p[0], out_p[1]
