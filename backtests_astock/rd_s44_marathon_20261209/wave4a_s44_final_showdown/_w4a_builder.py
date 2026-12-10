#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4a_builder.py — Unified TRUE_LIVE_S43 baseline & S0..S7 stepwise pool builder."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
MAR = CUR.parent
SIM = MAR.parent.parent

for _p in (
    MAR / "wave3a_live_parity_and_20cm_drill",
    MAR / "wave3c_exit_and_interaction_audit",
    MAR / "wave2a_10cm_ladder_ablation",
    MAR / "wave2b_20cm_ablation_merge",
    MAR / "wave2c_high_special_ablation_merge",
    MAR / "wave1c_abn_and_s4_refine",
    SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209",
    SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209",
    SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _ice_lib as il  # noqa: E402
import _q32_helpers as qh  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _w2a_common as wc2a  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import s5_s43_integration as s5i  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step3_q32_l2_abear_and_b2_agri as q32  # noqa: E402
import step4_family_merge_and_dual_s43 as s4_m  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402

RANGLU_SIDS = ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen")
P421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
W1_RULES = ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"]

FINAL_S44_CFG: dict[str, bool] = {
    "s1_bugfix_20cm": True,
    "s2_u1_abn": True,
    "s3_u2_vetol4": True,
    "s4_u3_34_dt17": True,
    "s4_u3_45_hq": True,
    "s5_u4_prio421": True,
    "s5_u4_sw2": True,
    "s5_u4_drop_l2_abear": True,
    "s6_u5_abn12_p14": True,
    "s7_u6_5ban_lt22t": True,
}


def cfg_zero(**overrides: bool) -> dict[str, bool]:
    base = {k: False for k in FINAL_S44_CFG}
    base.update(overrides)
    return base


def cfg_full(**overrides: bool) -> dict[str, bool]:
    base = dict(FINAL_S44_CFG)
    base.update(overrides)
    return base


def _build_2124_20cm_rows(
    pack: dict[str, Any], assets: dict[str, Any], drop_l2_abear: bool, fee: float,
) -> pd.DataFrame:
    """Build 2021-11-16..2024-12-31 live-aligned 20cm rows (L4 w/ B1+C1K, L2 live seesaw, L1)."""
    d20, mr, si = assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"]
    l4 = pack["l4"][pack["l4"]["dt"] < "2025-01-01"].copy()
    l2_all = qh.attach_l2_seesaw_5y(pack["l2"])
    l2 = l2_all[l2_all["dt"] < "2025-01-01"].copy()
    l1 = pack["l1"][pack["l1"]["dt"] < "2025-01-01"].copy()

    sc4 = l4["old_score_uni"].to_numpy(float) - l4["b1_pen"].fillna(0.0).to_numpy(float)
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    sc2_raw, _, km2 = qh.compute_l2_live_5y(l2, w_us_bear=0.0 if drop_l2_abear else 6.0, use_seesaw=True)
    sc2 = qh.apply_l2_c2_yield(l2, sc2_raw)
    sc1 = l1["old_score_uni"].to_numpy(float)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool)

    def _mk(df_s: pd.DataFrame, sc_a: np.ndarray, km_a: np.ndarray, sid: str, tier: str, em: str) -> pd.DataFrame:
        m = km_a & (sc_a >= 70.0) & (df_s["dt"].astype(str).str[:10] >= "2021-11-16") & (df_s["dt"].astype(str).str[:10] <= "2024-12-31")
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
                "reg_letter_10d": getattr(r, "reg_letter_10d", 0.0), "zdjk_active": getattr(r, "zdjk_active", False),
                "zdjk_json_same_dt": getattr(r, "zdjk_json_same_dt", False), "mkt_ice_3d_max": getattr(r, "mkt_ice_3d_max", 0),
                "l2_c2_yield_elig": False, "c2_yield_pen": 0.0, "l2_tiebreak_bonus": 0.0, "us_bear_sev": 0.0,
            })
        return pd.DataFrame(recs)

    return pd.concat([
        _mk(l4, sc4, km4, "s_20cm_l4_v11", "L4_V11_DeepOpen", "v11_4b"),
        _mk(l2, sc2, km2, "s_20cm_l2_inst", "L2_Inst", "simple2"),
        _mk(l1, sc1, km1, "s_20cm_l1_lowopen", "L1_LowOpen", "simp_exit"),
    ], ignore_index=True)


def load_w4a_bundle() -> dict[str, Any]:
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    pack = pickle.load(open(MAR / "wave2b_20cm_ablation_merge/_cache_w2b.pkl", "rb"))
    w3a = pickle.load(open(MAR / "wave3a_live_parity_and_20cm_drill/_cache_w3a_live_parity.pkl", "rb"))
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    d34 = pickle.load(open(wc2a.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))
    d45 = pickle.load(open(wc2a.CACHE_DIR / "w2a_4to5_data.pkl", "rb"))

    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}
    ref30, ref80 = sh2a.build_ref_lookups(pack["d30_9"]), sh2a.build_ref_lookups(pack["d80_9"])
    abn_c: dict = {}
    o34_b_raw = sh2a.get_3to4_s43_rows(d34, s42, "BASE", ref30, ref80, assets["bps_lu"], prev_m, dm, abn_c)
    o34_d_raw = sh2a.get_3to4_s43_rows(d34, s42, "DROP_T17", ref30, ref80, assets["bps_lu"], prev_m, dm, abn_c)
    o45_b = sh2a.get_4to5_s43_rows(d45, "BASE", ref30, ref80, assets["bps_lu"], prev_m, dm, abn_c)
    o45_h = sh2a.get_4to5_s43_rows(d45, "CLEAN_HALF_QUANT", ref30, ref80, assets["bps_lu"], prev_m, dm, abn_c)

    df34_all = d34["df_all"]
    pe34_fake_ut = {
        (str(r.dt)[:10], str(r.c6).zfill(6))
        for r in df34_all[(df34_all["sim_src"] == "pe34") & (~df34_all["can_buy"])].itertuples(index=False)
    }
    def _strip_fake(pair: tuple[list[dict], list[dict]]) -> tuple[list[dict], list[dict]]:
        return (
            [r for r in pair[0] if not (r["is_untrig"] and (r["buy_date"], r["code6"]) in pe34_fake_ut)],
            [r for r in pair[1] if not (r["is_untrig"] and (r["buy_date"], r["code6"]) in pe34_fake_ut)],
        )

    pre_c2_lu = q32._get_exact_l2_pre_c2_scores(w3a["modes"]["kpl_zsxq_fixed"]["d80"])

    # s_abn12 (S4_Pure & S3_Pure) & s_duli_4b (10.15+)
    px_b = pickle.load(open(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    df_abn = pd.read_parquet(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/p1_abn12_trades_full.parquet")
    m_s3 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s4 = m_s3 & df_abn["t1_days_since_last_zt"].between(1, 2)
    cal_5y_all = sorted({str(d)[:10] for d in assets["ra_full"]["cal_5y"]} | set(cal_full))
    abn_s4 = (s5i.build_abn_s4_records(df_abn[m_s4], px_b, cal_5y_all, "zt_ride_93", 0.0030),
              s5i.build_abn_s4_records(df_abn[m_s4], px_b, cal_5y_all, "zt_ride_93", 0.0080))
    abn_s3 = (s5i.build_abn_s4_records(df_abn[m_s3], px_b, cal_5y_all, "zt_ride_93", 0.0030),
              s5i.build_abn_s4_records(df_abn[m_s3], px_b, cal_5y_all, "zt_ride_93", 0.0080))
    for pair in (abn_s4, abn_s3):
        for adf in pair:
            for col, val in [("space_10d100_t1", 5.0), ("space_30d200_t1", 20.0), ("reg_letter_10d", 0), ("zdjk_active", False), ("mkt_ice_3d_max", 0)]:
                if col not in adf.columns:
                    adf[col] = val

    d4_raw = pd.read_parquet(MAR / "wave2c_high_special_ablation_merge/_cache/duli4b_with_abn.parquet")
    d4_oct = (s4_m.build_duli4b_s43_records(d4_raw, cal_full, "zt_ride", 0.0030, oct15_only=True),
              s4_m.build_duli4b_s43_records(d4_raw, cal_full, "zt_ride", 0.0080, oct15_only=True))

    df5_5y = pd.read_parquet(MAR / "wave2c_high_special_ablation_merge/_cache/s5ban_5y_enriched.parquet")
    mkt_t_map = dict(zip(df5_5y["buy_date"].astype(str) + "|" + df5_5y["code6"].astype(str).str.zfill(6), df5_5y["mkt_t"]))
    d5_sz = pack["df_5b"][pack["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = pack["df_d20"][pack["df_d20"]["l6b_switch_on"]].copy()
    t0_h2 = (pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True),
             pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True))
    t0_fy = (pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-01-01", "2026-12-03", False),
                        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True),
             pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-01-01", "2026-12-03", True),
                        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True))

    cm21_bear = (_build_2124_20cm_rows(pack, assets, False, 0.0030), _build_2124_20cm_rows(pack, assets, False, 0.0080))
    cm21_nob = (_build_2124_20cm_rows(pack, assets, True, 0.0030), _build_2124_20cm_rows(pack, assets, True, 0.0080))

    return {
        "assets": assets, "dm": dm, "pack": pack, "w3a": w3a, "pre_c2_lu": pre_c2_lu,
        "o34_b": _strip_fake(o34_b_raw), "o34_d": _strip_fake(o34_d_raw),
        "o34_b_raw": o34_b_raw, "o34_d_raw": o34_d_raw, "o45_b": o45_b, "o45_h": o45_h,
        "abn_s4": abn_s4, "abn_s3": abn_s3, "d4_oct": d4_oct,
        "mkt_t_map": mkt_t_map, "t0_h2": t0_h2, "t0_fy": t0_fy,
        "cm21_bear": cm21_bear, "cm21_nob": cm21_nob,
    }


def _select_20cm_2526(
    df20_raw: pd.DataFrame, rules: list[str], vetol4: bool, sw2_thr: int | None,
    l1_688: bool = False, l1_w2dt: bool = False, l1_a2: bool = False,
) -> pd.DataFrame:
    d = df20_raw.copy()
    sc = d["score"].astype(float).to_numpy(copy=True)
    st = d["sid"].astype(str).to_numpy()
    is_l1, is_l4 = (st == "s_20cm_l1_lowopen"), (st == "s_20cm_l4_v11")
    if l1_a2 and "l1_a2_delta" in d.columns:
        sc = np.where(is_l1, sc + d["l1_a2_delta"].fillna(0.0).to_numpy(float), sc)
    if l1_688:
        sc = np.where(is_l1 & d["code6"].astype(str).str.zfill(6).str.startswith(("688", "689")).to_numpy(bool), sc - 4.0, sc)
    if l1_w2dt and "t1_wave2_dt" in d.columns:
        sc = np.where(is_l1 & d["t1_wave2_dt"].fillna(False).to_numpy(bool), sc - 6.0, sc)
    d["score"] = sc
    keep = sc >= 70.0
    if sw2_thr is not None:
        keep &= ~((is_l1 | is_l4) & (d["sw2_max_stk"].fillna(0.0).to_numpy(float) >= float(sw2_thr)))
    sub = d[keep].copy()
    if sub.empty:
        return sub
    if rules or vetol4:
        sub = sub[~h7.build_filter_mask(sub, rules, vetol4)].copy()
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


def build_step_dfs(
    comp: dict[str, Any], cfg: dict[str, bool], track: str, fm: str, use_raw_w2a: bool = False,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float] | None]:
    fi = 0 if fm == "030" else 1
    base9 = comp["pack"]["d30_9"] if fm == "030" else comp["pack"]["d80_9"]
    non20 = base9[~base9["sid"].isin(RANGLU_SIDS)].copy()

    if cfg.get("s4_u3_34_dt17", False):
        r34 = comp["o34_d_raw"][fi] if use_raw_w2a else comp["o34_d"][fi]
        non20 = pd.concat([non20[non20["sid"] != "s_3to4"], pd.DataFrame(r34)], ignore_index=True)
    elif use_raw_w2a:
        non20 = pd.concat([non20[non20["sid"] != "s_3to4"], pd.DataFrame(comp["o34_b_raw"][fi])], ignore_index=True)

    if cfg.get("s4_u3_45_hq", False):
        non20 = pd.concat([non20[non20["sid"] != "s_4to5"], pd.DataFrame(comp["o45_h"][fi])], ignore_index=True)

    is_t0 = "TrackB" in track
    if is_t0:
        t0_df = comp["t0_fy"][fi] if "FY26" in track else comp["t0_h2"][fi]
        non20 = pd.concat([non20, t0_df], ignore_index=True)
        if cfg.get("s7_u6_5ban_lt22t", False):
            ks = non20["buy_date"].astype(str).str[:10] + "|" + non20["code6"].astype(str).str.zfill(6)
            non20 = non20[~((non20["sid"] == "s_5ban") & (ks.map(comp["mkt_t_map"]).fillna(0.0) >= 2.2))].copy()

    if cfg.get("s6_u5_abn12_p14", False):
        non20 = pd.concat([non20, comp["abn_s4"][fi]], ignore_index=True)

    rules = W1_RULES if cfg.get("s2_u1_abn", False) else []
    vetol4 = bool(cfg.get("s3_u2_vetol4", False))
    if rules or vetol4:
        non20 = non20[~h7.build_filter_mask(non20, rules, vetol4)].copy()

    sw2_thr = 4 if cfg.get("s5_u4_sw2", False) else None
    if track == "Hist_21_24_9Strat":
        df20 = comp["cm21_nob" if cfg.get("s5_u4_drop_l2_abear", False) else "cm21_bear"][fi].copy()
        if sw2_thr is not None:
            is_l14 = df20["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l4_v11"]).to_numpy(bool)
            df20 = df20[~(is_l14 & (df20["sw2_max_stk"].fillna(0.0).to_numpy(float) >= float(sw2_thr)))].copy()
        if rules or vetol4:
            df20 = df20[~h7.build_filter_mask(df20, rules, vetol4)].copy()
    else:
        md = "kpl_zsxq_fixed" if cfg.get("s1_bugfix_20cm", False) else "on_disk"
        d20_raw = comp["w3a"]["modes"][md]["d30" if fm == "030" else "d80"]
        if cfg.get("s5_u4_drop_l2_abear", False):
            d20_raw = q32._adj_l2_abear(d20_raw, 0.0, 0.0, comp["pre_c2_lu"])
        df20 = _select_20cm_2526(
            d20_raw, rules, vetol4, sw2_thr,
            bool(cfg.get("chk_l1_688", False)), bool(cfg.get("chk_l1_w2dt", False)), bool(cfg.get("chk_l1_a2", False)),
        )

    out = pd.concat([non20, df20], ignore_index=True).reset_index(drop=True)
    pmap = dict(s4.S42_PRIO)
    if is_t0:
        pmap.update({"s_5ban": 0.1, "s_duli_20cm": 0.2})
    if cfg.get("s6_u5_abn12_p14", False):
        pmap["s_abn12"] = 14.0
    sub_p = P421 if cfg.get("s5_u4_prio421", False) else None
    return out, pmap, sub_p
