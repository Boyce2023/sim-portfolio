#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3c_q38_builder.py — Build W1+W2A+W2B+W2C candidate pools (25-26 & 21-24 9-strat) & run chain-luck stripping."""
from __future__ import annotations

import json
import pickle
import re
from typing import Any

import numpy as np
import pandas as pd

import _w3c_lib as w3c
import _w2a_common as wc2a
import _w2a_s43_helper as sh2a
import _wave1c_lib as w1c
import _yf_data_lib as ydl
import s5_s43_integration as s5i
import step1_h7_s43_abn_filters as h7
import step2b_9strat_swap_sim as s2b
import step4_final_combos_and_plateau as w2b_s4
import step4_layer3_merged_s42_and_stress as s4
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL, REBUILD_PKL, load_daily_ashare


def load_all_components(assets: dict[str, Any], dm: pd.DataFrame) -> dict[str, Any]:
    pack = pickle.load(open(w3c.W2B_DIR / "_cache_w2b.pkl", "rb"))
    enr = pickle.load(open(w3c.W1C_DIR / "_cache/s41_enriched_with_abn.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    # W2A 3to4 (DropT17) & 4to5 (CleanHalfQuant) exact S4.3 overrides (covers both 21-24 and 25-26)
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    d34 = pickle.load(open(wc2a.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))
    d45 = pickle.load(open(wc2a.CACHE_DIR / "w2a_4to5_data.pkl", "rb"))

    # Note pack["d30_9"] already has C2 + abn + h6 + B1/B2/C1K columns
    ref30 = sh2a.build_ref_lookups(pack["d30_9"])
    ref80 = sh2a.build_ref_lookups(pack["d80_9"])
    abn_cache: dict = {}
    o34_dt17 = sh2a.get_3to4_s43_rows(d34, s42, "DROP_T17", ref30, ref80, assets["bps_lu"], prev_m, dm, abn_cache)
    o45_hq = sh2a.get_4to5_s43_rows(d45, "CLEAN_HALF_QUANT", ref30, ref80, assets["bps_lu"], prev_m, dm, abn_cache)

    # W2C s_abn12 S4_Pure records across full 5Y (2022-2026)
    px_b = pickle.load(open(w3c.SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    df_abn = pd.read_parquet(w3c.SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/p1_abn12_trades_full.parquet")
    m_s4 = (
        (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0)
        & df_abn["t1_days_since_last_zt"].between(1, 2)
        & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    )
    cal_5y_all = [str(d)[:10] for d in assets["ra_full"]["cal_5y"]] + [d for d in cal_full if d > "2026-11-16"]
    cal_5y_all = sorted(set(cal_5y_all))
    abn_30 = s5i.build_abn_s4_records(df_abn[m_s4], px_b, cal_5y_all, "zt_ride_93", 0.0030)
    abn_80 = s5i.build_abn_s4_records(df_abn[m_s4], px_b, cal_5y_all, "zt_ride_93", 0.0080)
    for adf in (abn_30, abn_80):
        for col, val in [("space_10d100_t1", 5.0), ("space_30d200_t1", 20.0), ("reg_letter_10d", 0), ("zdjk_active", False), ("mkt_ice_3d_max", 0)]:
            if col not in adf.columns:
                adf[col] = val

    # W2C s_5ban mkt_t map + Tier 0 SZ
    df5_5y = pd.read_parquet(w3c.W2C_DIR / "_cache/s5ban_5y_enriched.parquet")
    mkt_t_map = dict(zip(df5_5y["buy_date"].astype(str) + "|" + df5_5y["code6"].astype(str).str.zfill(6), df5_5y["mkt_t"]))
    d5_sz = pack["df_5b"][pack["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = pack["df_d20"][pack["df_d20"]["l6b_switch_on"]].copy()
    t0_h2_30 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                          h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    t0_h2_80 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                          h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)
    t0_fy_30 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-01-01", "2026-12-03", False),
                          h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    t0_fy_80 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-01-01", "2026-12-03", True),
                          h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)

    # 2021-2024 20cm rows from pack["l4"], pack["l2"], pack["l1"] (WITHOUT B1_pen pre-subtracted so flags toggle cleanly!)
    l4, l2, l1 = pack["l4"], pack["l2"], pack["l1"]
    l4_21 = l4[l4["dt"] < "2025-01-01"].copy()
    l2_21 = l2[l2["dt"] < "2025-01-01"].copy()
    l1_21 = l1[l1["dt"] < "2025-01-01"].copy()
    km4_21 = np.ones(len(l4_21), dtype=bool)
    km1_21 = (l1_21["old_elig_a"] | l1_21["old_elig_b"]).to_numpy(bool)
    km2_21 = (l2_21["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0)
    sc4_21 = l4_21["old_score_uni"].to_numpy(float)
    sc2_21 = np.where((l2_21["hn_chg_pct"].fillna(0.0).to_numpy(float) >= 10.0) | (l2_21["brok_orgs90"].fillna(0.0).to_numpy(float) >= 2.0),
                      np.maximum(70.01, l2_21["old_score_uni"].to_numpy(float) - 5.0), l2_21["old_score_uni"].to_numpy(float))
    sc1_21 = l1_21["old_score_uni"].to_numpy(float)

    def _mk21(df_s: pd.DataFrame, sc_a: np.ndarray, km_a: np.ndarray, sid: str, tier: str, em: str, fee: float) -> pd.DataFrame:
        # Temporarily reuse _make_s43_rows_from_5y logic for 2021-11-16..2024-12-31
        m = km_a & (sc_a >= 70.0) & (df_s["dt"].astype(str).str[:10] >= "2021-11-16") & (df_s["dt"].astype(str).str[:10] <= "2024-12-31")
        sub = df_s.loc[m].copy().reset_index(drop=True)
        if sub.empty:
            return pd.DataFrame()
        sub["score_new"] = sc_a[m]
        # Attach b1_pen / b2_clean / c1k_below / old_ov onto generated rows
        res_df = w2b_s4._make_s43_rows_from_5y.__wrapped__(sub) if False else None
        d20, mr, si = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
        import _sim_eval_lib as sel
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
                "t1_wave2_dt": getattr(r, "t1_wave2_dt", False), "ord_trig_today": getattr(r, "ord_trig_today", False),
                "ord_cnt_10d": getattr(r, "ord_cnt_10d", 0.0),
                "space_10d100_t1": getattr(r, "space_10d100_t1", np.nan), "space_30d200_t1": getattr(r, "space_30d200_t1", np.nan),
                "reg_letter_10d": getattr(r, "reg_letter_10d", 0.0), "zdjk_active": getattr(r, "zdjk_active", False),
                "zdjk_json_same_dt": getattr(r, "zdjk_json_same_dt", False), "mkt_ice_3d_max": getattr(r, "mkt_ice_3d_max", 0),
                "b1_pen": getattr(r, "b1_pen", 0.0), "b2_clean": getattr(r, "b2_clean", False),
                "c1k_below": getattr(r, "c1k_below", False), "old_ov": getattr(r, "old_ov", False),
            })
        return pd.DataFrame(recs)

    cm21_30 = pd.concat([
        _mk21(l4_21, sc4_21, km4_21, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b", 0.0030),
        _mk21(l2_21, sc2_21, km2_21, "s_20cm_l2_inst", "L2_Inst", "simple2", 0.0030),
        _mk21(l1_21, sc1_21, km1_21, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit", 0.0030),
    ], ignore_index=True)
    cm21_80 = pd.concat([
        _mk21(l4_21, sc4_21, km4_21, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b", 0.0080),
        _mk21(l2_21, sc2_21, km2_21, "s_20cm_l2_inst", "L2_Inst", "simple2", 0.0080),
        _mk21(l1_21, sc1_21, km1_21, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit", 0.0080),
    ], ignore_index=True)

    return {
        "pack": pack, "enr": enr, "o34_dt17": o34_dt17, "o45_hq": o45_hq,
        "abn_30": abn_30, "abn_80": abn_80, "mkt_t_map": mkt_t_map,
        "t0_h2": (t0_h2_30, t0_h2_80), "t0_fy": (t0_fy_30, t0_fy_80),
        "cm21": (cm21_30, cm21_80), "l1_all": l1,
    }


def apply_cfg_to_dfs(comp: dict[str, Any], cfg: dict[str, bool], scope: str, fm: str) -> tuple[pd.DataFrame, dict[str, float]]:
    pack = comp["pack"]
    base = pack["d30_9"] if fm == "030" else pack["d80_9"]
    d = base.copy()

    # For 2021-2024 Full 9-strat track, inject 20cm rows
    if scope == "IS21_24_FULL9":
        cm21 = comp["cm21"][0 if fm == "030" else 1]
        d = pd.concat([d, cm21], ignore_index=True)

    # U3: W2A 10cm precision (3to4 DropT17 &/or 4to5 HalfQuant)
    rep_sids = []
    add_rows = []
    if cfg.get("u3a_34", False):
        rep_sids.append("s_3to4")
        add_rows.extend(comp["o34_dt17"][0 if fm == "030" else 1])
    if cfg.get("u3b_45", False):
        rep_sids.append("s_4to5")
        add_rows.extend(comp["o45_hq"][0 if fm == "030" else 1])
    if rep_sids:
        d = d[~d["sid"].isin(rep_sids)].copy()
        if add_rows:
            d = pd.concat([d, pd.DataFrame(add_rows)], ignore_index=True)

    # Tier 0 (s_5ban + s_duli_20cm)
    is_t0 = ("Tier0" in scope) or ("T0" in scope)
    if is_t0:
        t0_df = comp["t0_fy"][0 if fm == "030" else 1] if "FY" in scope else comp["t0_h2"][0 if fm == "030" else 1]
        d = pd.concat([d, t0_df], ignore_index=True)

    # U5: s_abn12 S4_Pure P=14
    if cfg.get("u5_abn12", False):
        abn_df = comp["abn_30"] if fm == "030" else comp["abn_80"]
        d = pd.concat([d, abn_df], ignore_index=True)

    # U6: s_5ban < 2.2T guardrail
    if is_t0 and cfg.get("u6_5ban_lt22", False):
        ks = d["buy_date"].astype(str).str[:10] + "|" + d["code6"].astype(str).str.zfill(6)
        drop_5b = (d["sid"] == "s_5ban") & (ks.map(comp["mkt_t_map"]).fillna(0.0) >= 2.2)
        d = d[~drop_5b].copy()

    # U1 (A1..A4) & U2 (VetoL4_Ice>=3)
    rules = ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"] if cfg.get("u1_abn", False) else []
    if rules or cfg.get("u2_vetol4", False):
        m_drop = h7.build_filter_mask(d, rules, bool(cfg.get("u2_vetol4", False)))
        d = d[~m_drop].copy()

    # U4: W2B 20cm (split B1_250 alignment, B2+C1K alignment, and pure incremental items)
    st = d["sid"].astype(str).to_numpy()
    sc = d["score"].astype(float).to_numpy(copy=True)
    keep = np.ones(len(d), dtype=bool)
    is_l4, is_l1 = (st == "s_20cm_l4_v11"), (st == "s_20cm_l1_lowopen")
    if cfg.get("u4_b1_250", False):
        sc[is_l4] -= d["b1_pen"].fillna(0.0).to_numpy(float)[is_l4]
        keep &= (~is_l4) | (sc >= 70.0)
    if cfg.get("u4_b2_c1k", False):
        re_trad = re.compile(r"(?:生态|园林|百货|纺织|农|牧|城建|商贸|食品|实业|水泥|建设|贸易|地产|酒店|旅游|置业|建工|水务|环保|市政|燃气|供热|港务|高速|物流|包装|纸业|化纤|酒|物业)")
        is_b2 = d["name"].astype(str).str.replace(r"^(?:XD|XR|DR|\*?ST|S|\s)", "", regex=True).str.contains(re_trad).to_numpy(bool)
        keep &= ~(is_l4 & is_b2)
        keep &= ~(is_l4 & d["c1k_below"].fillna(False).to_numpy(bool) & d["old_ov"].fillna(False).to_numpy(bool))
    if cfg.get("u4_sw2", False):
        keep &= ~((is_l1 | is_l4) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) >= 4.0))
    if cfg.get("u4_w2dt", False):
        sc[is_l1 & d["t1_wave2_dt"].eq(True).to_numpy(bool)] -= 6.0
        keep &= (~is_l1) | (sc >= 70.0)
    if cfg.get("u4_688", False):
        is688 = d["code6"].astype(str).str.zfill(6).str.startswith(("688", "689")).to_numpy(bool)
        sc[is_l1 & is688] -= 4.0
        keep &= (~is_l1) | (sc >= 70.0)
    if cfg.get("u4_firstord", False):
        ford = d["ord_trig_today"].eq(True).to_numpy(bool) & (d["ord_cnt_10d"].fillna(0.0).to_numpy(float) == 0.0)
        sc[np.isin(st, ["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]) & ford] += 4.0
    d["score"] = sc
    d = d[keep].reset_index(drop=True)

    pmap = dict(s4.S42_PRIO)
    if is_t0:
        pmap.update({"s_5ban": 0.1, "s_duli_20cm": 0.2})
    if cfg.get("u5_abn12", False):
        pmap["s_abn12"] = 14.0
    return d, pmap
