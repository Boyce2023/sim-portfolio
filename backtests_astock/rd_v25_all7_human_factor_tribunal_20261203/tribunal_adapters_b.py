#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
tribunal_adapters_b.py — Exact Strategy Bundles (full + trunc2024) for high, 20cm, fangong + All-7 Loader.
Zero yfinance (D12). Read-only.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
TRIB_DIR = Path(__file__).resolve().parent
REBUILD_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
V231_DIR = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
V25_MIRROR_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
AUDIT_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"

for _p in (TRIB_DIR, REBUILD_DIR, V231_DIR, V25_MIRROR_DIR, AUDIT_DIR, DEEP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import intraday_sell_engine as ise  # noqa: E402
import step1_20cm_rebuild as s1_20  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
import tribunal_adapters_a as ta  # noqa: E402
import tribunal_lib as tl  # noqa: E402


def build_high_side(
    cv: dict[str, Any], feat_hi: pd.DataFrame, lu_o2t1c: dict[tuple[str, str], float], reg_idx: pd.DataFrame,
) -> pd.DataFrame:
    ph = cv["pools_ext"]["high"].copy()
    ph["c6"] = ph["code"].astype(str).str.zfill(6)
    ph["buy_date"] = ph["buy_date"].astype(str).str[:10]
    fh = feat_hi[["buy_date", "c6", "us_overnight_ret", "a2_us_s4_1d", "lifecycle_stage", "m1_pion_sh_3d"]].drop_duplicates(["buy_date", "c6"])
    ph = ph.merge(fh, on=["buy_date", "c6"], how="left")
    ph = ta._attach_raw_o2t1c(ph, lu_o2t1c)
    ph = ta._attach_mkt_cold(ph, reg_idx)

    us1 = ph["us_overnight_ret"].to_numpy(float)
    uss4 = ph["a2_us_s4_1d"].to_numpy(float)
    us_drop = (np.isfinite(us1) & (us1 < -0.03)) | (np.isfinite(uss4) & (uss4 < -0.03))
    early_v = (ph["lifecycle_stage"].astype(str) == "Early_Launch_D1_D3").to_numpy(bool)
    dual_ok = (~us_drop) & (~early_v)
    sh3 = ph["m1_pion_sh_3d"].fillna(-1.0).to_numpy(float)

    ph["dual_ok"] = dual_ok
    ph["v231_sweet_bonus"] = np.where(dual_ok & (ph["orig_score"].astype(float) >= 88.0) & (sh3 > 0.04) & (sh3 <= 0.22), 6.0, 0.0)
    ph["net_ret_030"] = ph["net_ret_030"].astype(float)
    ph["net_ret_080"] = ph["net_ret_080"].astype(float)
    ph["mtm_030"] = ph["mtm_5y_030"]
    ph["mtm_080"] = ph["mtm_5y_080"]
    ph["is_untrig"] = False
    ph["gate_ok"] = ph["can_buy_hygiene"].fillna(True).to_numpy(bool) & dual_ok
    ph["score_base_22"] = ph["orig_score"].astype(float)
    ph["score_v25"] = ph["orig_score"].astype(float) + ph["v231_sweet_bonus"].astype(float)
    ph["orig_pass_v25"] = ph["gate_ok"].to_numpy(bool) & (ph["orig_score"].astype(float) >= 88.0)
    return ph


def build_20cm_side(
    df20_h: pd.DataFrame, df20_tf: pd.DataFrame | None, feat20: pd.DataFrame,
    lu_o2t1c: dict[tuple[str, str], float], reg_idx: pd.DataFrame,
) -> pd.DataFrame:
    d20 = df20_h.copy()
    if df20_tf is not None and not df20_tf.empty:
        pre11 = d20[d20["buy_date"] <= "2026-11-11"].copy()
        d20 = pd.concat([pre11, df20_tf], ignore_index=True).sort_values(["buy_date", "c6"]).reset_index(drop=True)
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20["c6"] = d20["code6"].astype(str).str.zfill(6) if "code6" in d20.columns else d20["c6"].astype(str).str.zfill(6)

    f_cols = ["buy_date", "c6", "m1_zt_1d", "m1_early_turn_1d", "m2_sw2_flash_avail", "m2_sw2_heat_z60", "m2_sw2_ew_ret5", "m4_t1_peer_open_avg", "delta_thm"]
    f20 = feat20[f_cols].drop_duplicates(["buy_date", "c6"])
    drop_ov = [c for c in f_cols[2:] if c in d20.columns]
    if drop_ov:
        d20 = d20.drop(columns=drop_ov)
    d20 = d20.merge(f20, on=["buy_date", "c6"], how="left")
    if df20_tf is not None and not df20_tf.empty:
        # Preserve TF phy_* theme terms where feat20 ends at 2026-11-16
        for dst_c, phy_c, val_fn in [
            ("delta_thm", "delta_thm", None),
        ]:
            pass
    fa = (d20["m2_sw2_flash_avail"].fillna(0) == 1).to_numpy(bool)
    zt1 = d20["m1_zt_1d"].fillna(0).to_numpy(float)
    et1 = d20["m1_early_turn_1d"].fillna(0).to_numpy(float)
    hz = d20["m2_sw2_heat_z60"].to_numpy(float)
    px5 = d20["m2_sw2_ew_ret5"].to_numpy(float)
    opa = d20["m4_t1_peer_open_avg"].to_numpy(float)

    d20["t20_m1_nosiphon"] = np.where((zt1 >= 1) & (et1 == 0), 4.0, 0.0)
    d20["t20_m1_orphan"] = np.where(zt1 == 0, -4.0, 0.0)
    d20["t20_m2_dead"] = np.where(fa & np.isfinite(hz) & np.isfinite(px5) & (hz >= 0.8) & (px5 <= 0.01), -5.0, 0.0)
    d20["t20_m4_peer_dn"] = np.where(np.isfinite(opa) & (opa < -0.02), -6.0, 0.0)
    if "phy_m1_nosiphon" in d20.columns:
        m_tf_r = d20["buy_date"] > "2026-11-11"
        if m_tf_r.any():
            d20.loc[m_tf_r, "t20_m1_nosiphon"] = np.where(d20.loc[m_tf_r, "phy_m1_nosiphon"].fillna(0) > 0, 4.0, 0.0)
            d20.loc[m_tf_r, "t20_m1_orphan"] = np.where(d20.loc[m_tf_r, "phy_m1_orphan"].fillna(0) > 0, -4.0, 0.0)
            d20.loc[m_tf_r, "t20_m4_peer_dn"] = np.where(d20.loc[m_tf_r, "phy_m4_peer_open"].fillna(0) < -0.02, -6.0, 0.0)

    d20["delta_thm_sum"] = d20["t20_m1_nosiphon"] + d20["t20_m1_orphan"] + d20["t20_m2_dead"] + d20["t20_m4_peer_dn"]
    d20 = ta._attach_raw_o2t1c(d20, lu_o2t1c)
    d20 = ta._attach_mkt_cold(d20, reg_idx)
    d20["net_ret_030"] = d20["v25_net_ret_030"].astype(float)
    d20["net_ret_080"] = d20["v25_net_ret_080"].astype(float)
    d20["exit_date"] = d20["v25_exit_date"].astype(str).str[:10]
    d20["exit_hhmm"] = d20["v25_exit_hhmm"].astype(int)
    d20["mtm_030"] = d20["v25_mtm_030"]
    d20["mtm_080"] = d20["v25_mtm_080"]
    d20["buy_hhmm"] = 925
    d20["is_untrig"] = False
    d20["gate_ok"] = True
    is_pre23 = (d20["buy_date"] < "2023-01-03").to_numpy(bool)
    base_raw = np.where(is_pre23, d20["orig_score"].astype(float), d20["stack_c50"].astype(float))
    d20["base_v25_sort"] = base_raw
    d20["score_v25"] = base_raw + d20["delta_thm_sum"].astype(float)
    d20["thr_v25"] = np.where(is_pre23, 82.0, 80.0)
    d20["orig_pass_v25"] = d20["score_v25"].to_numpy(float) >= d20["thr_v25"].to_numpy(float)
    d20["score_noml"] = d20["orig_score"].astype(float) + d20["delta_thm_sum"].astype(float)
    return d20


def build_fangong_side(
    w2_fg: pd.DataFrame, feat_fg: pd.DataFrame, max_dt: str,
    lu_o2t5c: dict[tuple[str, str], float], reg_idx: pd.DataFrame,
) -> pd.DataFrame:
    sub = w2_fg[(~w2_fg["is_live_holdout"]) & (w2_fg["p_gate"] == 0) & (w2_fg["in_tape17"])].copy()
    sub["t0_date"] = sub["t0_date"].astype(str).str[:10]
    sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
    sub["c6"] = sub["code6"].astype(str).str.zfill(6)
    sub = sub[sub["buy_date"] <= max_dt].sort_values(["buy_date", "c6"]).drop_duplicates(["buy_date", "c6"], keep="first").reset_index(drop=True)

    f_cols = ["t0_date", "c6", "m1_zt_1d", "m1_big_yizi_1d", "m2_sw2_flash_avail", "m2_sw2_news_minus_px", "m3_best_ml_gap", "m4_t0_yizi_cnt", "delta_thm"]
    f_sub = feat_fg[feat_fg["in_tape17"]][f_cols].drop_duplicates(["t0_date", "c6"])
    sub = sub.merge(f_sub, on=["t0_date", "c6"], how="left")

    # Decompose all 11 M4 rules cleanly (verified 0.0 diff vs M4_PureTape_Integer_int!)
    b5 = sub["bias_ma5_pre"].to_numpy(float)
    rm1 = sub["r1_tminus1"].to_numpy(float)
    sub["fg_bias_ma5"] = np.where(b5 <= -0.08, 4.0, np.where(b5 <= -0.04, 2.0, np.where(b5 > 0.01, -2.0, 0.0)))
    sub["fg_r1_tm1"] = np.where(rm1 <= -0.03, 2.0, np.where(rm1 > 0.03, -2.0, 0.0))
    sub["fg_dd20_pre"] = sub["p1_washout"].astype(float) - sub["fg_bias_ma5"] - sub["fg_r1_tm1"]
    sub["fg_r1_t0"] = np.clip(np.floor(sub["r1_t0"].to_numpy(float) * 100.0) - 5.0, 0.0, 15.0)
    up = sub["upper_shadow_t0"].to_numpy(float)
    amtr = sub["amt_ratio20_t0"].to_numpy(float)
    sub["fg_upshad_t0"] = np.where(up <= 0.05, 3.0, np.where(up <= 0.12, 1.0, np.where(up >= 0.18, -3.0, 0.0)))
    sub["fg_amtr20_t0"] = np.where((amtr >= 1.2) & (amtr <= 4.5), 2.0, np.where(amtr < 0.8, -1.0, 0.0))
    sub["fg_zt_t0"] = sub["p2_thrust"].astype(float) - sub["fg_r1_t0"] - sub["fg_upshad_t0"] - sub["fg_amtr20_t0"]
    rk = sub["in_sw2_ret_rank_t0"].to_numpy(float)
    br = sub["sw2_breadth_t0"].to_numpy(float)
    sub["fg_sw2_rk"] = np.where(rk >= 0.90, 3.0, np.where(rk >= 0.75, 1.0, np.where(rk < 0.40, -2.0, 0.0)))
    sub["fg_sw2_br"] = np.where(br >= 0.45, 2.0, 0.0)
    gt1 = sub["gap_t1"].to_numpy(float)
    lfmv = np.log(np.maximum(sub["fmv_yi"].to_numpy(float), 0.1))
    sub["fg_gap_t1"] = np.where((gt1 >= -0.025) & (gt1 <= 0.035), 3.0, np.where(gt1 >= 0.05, -2.0, 0.0))
    sub["fg_fmv_yi"] = np.where(lfmv <= 4.3, 2.0, np.where(lfmv >= 5.5, -2.0, 0.0))

    # Decompose 5 S_Fangong_Theme rules cleanly
    fa = (sub["m2_sw2_flash_avail"].fillna(0) == 1).to_numpy(bool)
    zt1 = sub["m1_zt_1d"].fillna(0).to_numpy(float)
    byz = sub["m1_big_yizi_1d"].fillna(0).to_numpy(float)
    nmp = sub["m2_sw2_news_minus_px"].to_numpy(float)
    gap = sub["m3_best_ml_gap"].fillna(999).to_numpy(float)
    t0yz = sub["m4_t0_yizi_cnt"].fillna(0).to_numpy(float)
    sub["fg_m1_width"] = np.where(zt1 >= 3, 2.0, np.where((zt1 == 1) | (zt1 == 2), -2.0, 0.0))
    sub["fg_m1_big_yizi"] = np.where(byz >= 1, -3.0, 0.0)
    sub["fg_m2_spring"] = np.where(fa & np.isfinite(nmp) & (nmp >= 0.30), 2.0, 0.0)
    sub["fg_m3_old90"] = np.where(gap > 90, -2.0, 0.0)
    sub["fg_m4_t0_yizi"] = np.where(t0yz >= 1, -2.0, 0.0)
    sub["delta_thm_sum"] = sub["fg_m1_width"] + sub["fg_m1_big_yizi"] + sub["fg_m2_spring"] + sub["fg_m3_old90"] + sub["fg_m4_t0_yizi"]

    sub["code6"] = sub["c6"]
    sub["o2t5c_030"] = [lu_o2t5c.get((r.buy_date, r.c6), float(r.ret_h5)) for r in sub.itertuples(index=False)]
    sub["o2t1c_030"] = sub["o2t5c_030"]
    sub = ta._attach_mkt_cold(sub, reg_idx)
    sub["net_ret_030"] = sub["ret_h5"].astype(float)
    sub["net_ret_080"] = ((1.0 + sub["ret_h5"].astype(float)) / (1.0 - 0.0030) * (1.0 - 0.0080) - 1.0)
    sub["score_v25"] = sub["M4_PureTape_Integer"].astype(float) + sub["delta_thm_sum"].astype(float)
    sub["orig_score"] = sub["score_v25"]
    sub["gate_ok"] = True
    sub["orig_pass_v25"] = True
    return sub


def sim_fangong_waves_from_scores(
    df_fg: pd.DataFrame, score_vec: np.ndarray, c_assets: dict[str, Any],
    fee_rt: float = 0.0030, max_dt: str | None = None,
) -> pd.DataFrame:
    """Exact causal Top-3 Equal-Weight Wave simulator using ise.sim_fangong_wave_causal."""
    w = df_fg.copy()
    w["rk_val"] = score_vec
    srt = w.sort_values(["t0_date", "rk_val", "ticker"], ascending=[True, False, True], kind="mergesort")
    rows = []
    for t0, g in srt.groupby("t0_date", sort=False):
        bdt = str(g["buy_date"].iloc[0])[:10]
        top3 = g.head(3)
        wv = {
            "t0_date": str(t0)[:10], "buy_date": bdt,
            "score": float(top3["rk_val"].mean()),
            "legs": [{"c6": str(r.c6).zfill(6), "name": str(r.name), "rk": float(r.rk_val)} for r in top3.itertuples(index=False)],
        }
        res = ise.sim_fangong_wave_causal(wv, c_assets, None, fee_rt=fee_rt, max_dt=max_dt)
        if res:
            res["o2t1c_030"] = float(top3["o2t5c_030"].mean())
            res["o2t5c_030"] = float(top3["o2t5c_030"].mean())
            rows.append(res)
    return pd.DataFrame(rows)


def load_all_context_and_bundles() -> dict[str, Any]:
    P = pickle.load(open(TRIB_DIR / "_cache/tribunal_precomp.pkl", "rb"))
    ra_full = pickle.load(open(REBUILD_DIR / "_cache/rebuild_assets_full.pkl", "rb"))
    ra_tr = pickle.load(open(REBUILD_DIR / "_cache/rebuild_assets_trunc2024.pkl", "rb"))
    feat_full = pickle.load(open(V231_DIR / "_cache/pit_features_full.pkl", "rb"))
    feat_tr = pickle.load(open(V231_DIR / "_cache/pit_features_trunc2024.pkl", "rb"))
    exp20 = pickle.load(open(REBUILD_DIR / "_cache/step1_20cm_export.pkl", "rb"))
    exp23_34 = pickle.load(open(REBUILD_DIR / "_cache/step3_2to3_3to4_results.pkl", "rb"))
    st2 = pickle.load(open(V25_MIRROR_DIR / "_cache/stage2_trades_030.pkl", "rb"))
    audit_tf = json.loads((AUDIT_DIR / "part2_true_future_pnl.json").read_text(encoding="utf-8"))
    w2_fg = pd.read_parquet(SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")

    tf_data = P["tf_data_full"]
    tf_base_030 = s4.build_tf_base_records(tf_data, audit_tf, fee_rt=0.0030)
    tf_base_080 = s4.build_tf_base_records(tf_data, audit_tf, fee_rt=0.0080)

    lu1 = P["mc_raw"]["o2t1c_lu"]
    lu5 = P["mc_raw"]["o2t5c_lu"]
    df20_tf_att = s1_20.attach_tf_exits(ra_full["df20_tf"].copy(), tf_data, ra_full["cal_5y"])
    # Attach exact mtm_030 / mtm_080 onto df20_tf_att so TF 20cm variants merge seamlessly into V25.0
    if not df20_tf_att.empty:
        _csim20 = {
            "cal_5y": tf_data["cal_w"], "max_dt": tf_data["cal_w"][-1],
            "daily_by_code": tf_data["daily_by_code"], "b5m": tf_data["b5m"], "b1m": tf_data["b1m"],
            "sh_map": {}, "sz_map": {}, "mkt_regime": tf_data["mkt_regime_t1"],
            "states_3to4": {}, "states_4to5": {}, "dira_tight80_keys": set(), "tape_map": {},
        }
        _cfg20 = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
        _cset20 = set(tf_data["cal_w"])
        _m30_tf, _m80_tf = [], []
        for _r20 in df20_tf_att.to_dict("records"):
            _s30 = ise.sim_trade_causal(_r20, "20cm", _csim20, _cfg20, fee_rt=0.0030, cal_set=_cset20, strict_base_t1=True)
            _s80 = ise.sim_trade_causal(_r20, "20cm", _csim20, _cfg20, fee_rt=0.0080, cal_set=_cset20, strict_base_t1=True)
            _m30_tf.append(_s30["mtm_pairs_json"]); _m80_tf.append(_s80["mtm_pairs_json"])
        df20_tf_att["v25_mtm_030"] = _m30_tf
        df20_tf_att["v25_mtm_080"] = _m80_tf
    bundles = {
        "1to2": {
            "full": ta.build_1to2_side(ra_full["c_v22"], P["u12_full"], lu1, ra_full["reg_idx"]),
            "trunc": ta.build_1to2_side(ra_tr["c_v22"], P["u12_trunc"], lu1, ra_tr["reg_idx"]),
            "orig_dof": 64, "base_hard_dof": 14, "ml_rules": 0, "tier_mode": "1to2",
        },
        "2to3": {
            "full": ta.build_2to3_side(ra_full["c_v22"], P["sim23_34"]["full"]["2to3"], lu1, ra_full["reg_idx"]),
            "trunc": ta.build_2to3_side(ra_tr["c_v22"], P["sim23_34"]["trunc2024"]["2to3"], lu1, ra_tr["reg_idx"]),
            "orig_dof": 41, "base_hard_dof": 11, "ml_rules": 10, "tier_mode": "2to3",
        },
        "3to4": {
            "full": ta.build_3to4_side(ra_full["c_v22"], P["sim23_34"]["full"]["3to4"], lu1, ra_full["reg_idx"]),
            "trunc": ta.build_3to4_side(ra_tr["c_v22"], P["sim23_34"]["trunc2024"]["3to4"], lu1, ra_tr["reg_idx"]),
            "orig_dof": 44, "base_hard_dof": 12, "ml_rules": 0, "tier_mode": "3to4",
        },
        "4to5": {
            "full": ta.build_4to5_side(P["df45_full"], lu1, ra_full["reg_idx"]),
            "trunc": ta.build_4to5_side(P["df45_trunc"], lu1, ra_tr["reg_idx"]),
            "orig_dof": 28, "base_hard_dof": 7, "ml_rules": 0, "tier_mode": "4to5",
        },
        "high": {
            "full": build_high_side(ra_full["c_v22"], feat_full["high"], lu1, ra_full["reg_idx"]),
            "trunc": build_high_side(ra_tr["c_v22"], feat_tr["high"], lu1, ra_tr["reg_idx"]),
            "orig_dof": 38, "base_hard_dof": 10, "ml_rules": 0, "tier_mode": "high",
        },
        "20cm": {
            "full": build_20cm_side(ra_full["df20_hist"], df20_tf_att, feat_full["20cm"], lu1, ra_full["reg_idx"]),
            "trunc": build_20cm_side(ra_tr["df20_hist"], None, feat_tr["20cm"], lu1, ra_tr["reg_idx"]),
            "orig_dof": 59, "base_hard_dof": 10, "ml_rules": 28, "tier_mode": "20cm",
        },
        "fangong": {
            "full": build_fangong_side(w2_fg, feat_full["fangong"], "2026-11-16", lu5, ra_full["reg_idx"]),
            "trunc": build_fangong_side(w2_fg, feat_tr["fangong"], "2024-12-31", lu5, ra_tr["reg_idx"]),
            "orig_dof": 24, "base_hard_dof": 6, "ml_rules": 0, "tier_mode": "jiushi",
        },
    }
    return {
        "P": P, "ra_full": ra_full, "ra_tr": ra_tr,
        "feat_full": feat_full, "feat_tr": feat_tr,
        "exp20": exp20, "exp23_34": exp23_34, "st2": st2,
        "tf_data": tf_data, "tf_base_030": tf_base_030, "tf_base_080": tf_base_080,
        "bundles": bundles,
    }
