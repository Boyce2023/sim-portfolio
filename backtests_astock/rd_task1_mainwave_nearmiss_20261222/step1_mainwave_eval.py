#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_mainwave_eval.py — Build strict-PIT Main-Wave tagged pools & evaluate all D15 matrices."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT = Path(__file__).resolve().parent
CACHE = OUT / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2_PKL = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w2_astock2_scoring_system/_cache/w2_scored_pools_2y.pkl"
RAW_1TO2 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache/raw_1to2.pkl"
NM_DIR = SIM / "backtests_astock/rd_nearmiss_astock2_multiwindow_20261222"
if str(NM_DIR) not in sys.path:
    sys.path.insert(0, str(NM_DIR))

from _nm_eval_lib import eval_signals_table  # noqa: E402
from _nm_kpl_map import load_pit_zt_plate_lookup  # noqa: E402
from _w2_common import STRAT_SCALE  # noqa: E402
from _t1_tagger import tag_all_mainwaves  # noqa: E402
from _t1_wave_builder import load_c1_and_rd082, load_mwr_pit, load_stock_elo_lookup, load_track_ew_momentum  # noqa: E402


def build_near_pct(df: pd.DataFrame, pct: float) -> pd.Series:
    untrig = df["is_untrig"].fillna(False).to_numpy(bool) if "is_untrig" in df.columns else np.zeros(len(df), dtype=bool)
    sc = df["score_fjoint"].to_numpy(float)
    thr = df["thr"].to_numpy(float)
    mg = sc - thr
    scales = df["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float)
    ok = (mg < 0.0) & (mg >= -pct * scales) & (~untrig) & np.isfinite(df["net_ret_080"].to_numpy(float))
    return pd.Series(ok, index=df.index)


WAVE_KEYS = [
    ("REF_Today_Top1", "ref_today_t1"),
    ("REF_Today_Top2", "ref_today_t2"),
    ("REF_Today_Top3", "ref_today_t3"),
    ("REF_Past5d_Top1", "ref_p5d_t1"),
    ("REF_Strk_Eq2_RD075", "ref_strk_eq2"),
    ("MW1_C1_T1_2d", "mw1_c1_t1_2d"),
    ("MW1_C1_T1_5d", "mw1_c1_t1_5d"),
    ("MW1_C1_T1_10d", "mw1_c1_t1_10d"),
    ("MW1_C1_0925_d0", "mw1_c1_0925_d0"),
    ("MW1_C1_0925_2d", "mw1_c1_0925_2d"),
    ("MW1_C1_0925_5d", "mw1_c1_0925_5d"),
    ("MW1_C1_0925_10d", "mw1_c1_0925_10d"),
    ("MW1_Base_T1_5d", "mw1_base_t1_5d"),
    ("MW1_Base_0925_d0", "mw1_base_0925_d0"),
    ("MW1_Base_0925_5d", "mw1_base_0925_5d"),
    ("MW1_PreAlert_T1", "mw1_prealert_t1"),
    ("MW1_BWHit_T1", "mw1_bwhit_t1"),
    ("MW1_RD082_0925_d0", "mw1_rd082_0925_d0"),
    ("MW1_RD082_0925_5d", "mw1_rd082_0925_5d"),
    ("MW1_RD082_T1_5d", "mw1_rd082_t1_5d"),
    ("MW1_RD082Both_0925_d0", "mw1_rd082both_0925_d0"),
    ("MW1_RD082Both_0925_5d", "mw1_rd082both_0925_5d"),
    ("MW2_Strk2_Cur", "mw2_strk2_cur"),
    ("MW2_Strk3_Cur", "mw2_strk3_cur"),
    ("MW2_Strk4_Cur", "mw2_strk4_cur"),
    ("MW2_Strk2_R2d", "mw2_strk2_r2d"),
    ("MW2_Strk3_R2d", "mw2_strk3_r2d"),
    ("MW2_Strk4_R2d", "mw2_strk4_r2d"),
    ("MW2_Cnt5_Top1_ge2", "mw2_cnt5_t1_ge2"),
    ("MW2_Cnt5_Top1_ge3", "mw2_cnt5_t1_ge3"),
    ("MW2_Cnt5_Top3_ge3", "mw2_cnt5_t3_ge3"),
    ("MW3_PureMom10_MA", "mw3_pure_mom10_ma"),
    ("MW3_PureMA10Wave", "mw3_pure_ma10wave"),
    ("MW3_A2Top2_Mom10_MA", "mw3_t2_mom10_ma"),
    ("MW3_P5Top2_Mom10_MA", "mw3_p5t2_mom10_ma"),
    ("MW3_P5Top2_MA10Wave", "mw3_p5t2_ma10wave"),
    ("MW3_P5Top1_MA10Wave", "mw3_p5t1_ma10wave"),
    ("MW3_C1_5d_MA10Wave", "mw3_c1_5d_ma10wave"),
]


def make_specs(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    specs: list[tuple[str, str, pd.Series]] = [
        ("BASE", "ALL_NEARMISS_BASE", pd.Series(True, index=df.index)),
        ("BASE", "IN_L3_POOL_BASE", df["in_l3_pool"]),
        ("BASE", "IN_L3_TECHA_BASE", df["in_l3_pool"] & df["is_tech_a"]),
        ("BASE", "HAS_L1_MAP_BASE", df["has_l1_map"]),
        ("BASE", "NON_L3_POOL_BASE", ~df["in_l3_pool"]),
        ("BASE", "BROAD_ONLY_BASE", df["has_l1_map"] & (~df["in_l3_pool"])),
        ("MW4", "MW4_ZhuSheng_L3_TechA", df["mw4_zhusheng_ta"]),
        ("MW4", "MW4_ZhuSheng_L3_All", df["mw4_zhusheng_l3"]),
        ("MW4", "MW4_ZhuSheng_BroadL1", df["mw4_zhusheng_l1"]),
        ("MW4", "MW4_ZhuSheng_BroadOnly", df["mw4_zhusheng_l1"] & (~df["in_l3_pool"])),
        ("MW4", "MW4_Up_BroadL1", df["mw4_up_l1"]),
        ("MW4", "MW4_Fade_BroadL1_NEGCTRL", df["mw4_fade_l1"]),
        ("MW4", "MW4_ZS_and_P5T2_TechA", df["mw4_zs_and_p5t2_ta"]),
        ("MW4", "MW4_ZS_and_P5T2_BroadL1", df["mw4_zs_and_p5t2_b1"]),
        ("MW4", "MW4_ZS_and_T3_BroadL1", df["mw4_zs_and_t3_b1"]),
    ]
    for lbl, wk in WAVE_KEYS:
        specs.append(("L3_TECH", f"{lbl}_L3TechA", df[f"{wk}_ta"]))
        specs.append(("L3_ALL", f"{lbl}_L3All", df[f"{wk}_l3"]))
        specs.append(("BROAD", f"{lbl}_BroadL1KPL", df[f"{wk}_b1"]))
        specs.append(("BROAD_ONLY", f"{lbl}_BroadOnly_NoL3", df[f"{wk}_b1"] & (~df[f"{wk}_l3"])))
    return specs


def main() -> None:
    t0 = time.time()
    w2 = pickle.load(open(W2_PKL, "rb"))
    pool = w2["pool"].copy()
    pool["buy_date"] = pool["buy_date"].astype(str).str[:10]
    pool["sig_date"] = pool["sig_date"].astype(str).str[:10]
    pool["code6"] = pool["code6"].astype(str).str.zfill(6)

    r12 = pickle.load(open(RAW_1TO2, "rb"))
    r12 = r12[r12["dt"].astype(str) >= "2025-01-01"].copy().reset_index(drop=True)
    r12["buy_date"] = r12["dt"].astype(str).str[:10]
    r12["sig_date"] = r12["sig_date"].astype(str).str[:10]
    r12["code6"] = r12["c6"].astype(str).str.zfill(6)
    r12["net_ret_120"] = (1.0 + r12["net_ret_080"].astype(float)) / 0.992 * 0.988 - 1.0

    print("Loading c1+rd082, mwr, track EW momentum, KPL zt, stock_wave_elo...")
    c1_df, _, _, _, _ = load_c1_and_rd082()
    mwr_dts, mwr_by_dt = load_mwr_pit()
    l3_mom, l1_mom, ad_spot = load_track_ew_momentum(w2["l3_info"])
    zt_exact, zt_by_code = load_pit_zt_plate_lookup()
    all_keys = pd.concat([pool[["sig_date", "code6"]], r12[["sig_date", "code6"]]], ignore_index=True)
    elo_lut = load_stock_elo_lookup(all_keys)
    print(f"Loaded in {time.time()-t0:.1f}s | c1={len(c1_df)} mwr_dts={len(mwr_dts)} elo_keys={len(elo_lut)}")

    tpool, freq_df = tag_all_mainwaves(pool, w2["daily_sig"], w2["l3_info"], c1_df, l3_mom, l1_mom, mwr_dts, mwr_by_dt, elo_lut, zt_exact, zt_by_code)
    r12_tag, _ = tag_all_mainwaves(r12, w2["daily_sig"], w2["l3_info"], c1_df, l3_mom, l1_mom, mwr_dts, mwr_by_dt, elo_lut, zt_exact, zt_by_code, plate_col="plate")

    pickle.dump({"tpool": tpool, "r12_tag": r12_tag, "freq_df": freq_df, "ad_spot": ad_spot}, open(CACHE / "t1_tagged_pools.pkl", "wb"))

    # Trigger frequency summary
    freq_sum = {
        "n_days": len(freq_df),
        "c1_buy_days": int(freq_df["c1_buy"].sum()),
        "base_buy_days": int(freq_df["base_buy"].sum()),
        "rd082_strong_days": int(freq_df["rd082_strong"].sum()),
        "l1_strk_ge2": int((freq_df["strk_l1"] >= 2).sum()),
        "l1_strk_ge3": int((freq_df["strk_l1"] >= 3).sum()),
        "l1_strk_ge4": int((freq_df["strk_l1"] >= 4).sum()),
        "l3_strk_ge2": int((freq_df["strk_l3"] >= 2).sum()),
        "l3_strk_ge3": int((freq_df["strk_l3"] >= 3).sum()),
        "l3_strk_ge4": int((freq_df["strk_l3"] >= 4).sum()),
        "pre_alert_days": int(freq_df["pre_alert"].sum()),
        "bw_hit_days": int(freq_df["bw_hit"].sum()),
    }
    pd.DataFrame([freq_sum]).to_csv(OUT / "mw_trigger_frequency.csv", index=False)
    print("Freq summary:", freq_sum)
    print("Dec 2026 streak check:", freq_df[freq_df["trade_date"] >= "2026-12-14"][["trade_date", "l3_id_1", "l1_name_1", "strk_l3", "strk_l1", "c1_buy", "rd082_strong"]].to_string(index=False))

    # Matrices for +5%, +8%, +10%, +12%
    width_rows = []
    for pct, tag in [(0.05, "5pct"), (0.08, "8pct"), (0.10, "10pct"), (0.12, "12pct")]:
        sub = tpool.loc[build_near_pct(tpool, pct)].copy()
        ctrl = {
            "BASE": sub, "MW4": sub,
            "L3_TECH": sub[sub["in_l3_pool"] & sub["is_tech_a"]],
            "L3_ALL": sub[sub["in_l3_pool"]],
            "BROAD": sub[sub["has_l1_map"]],
            "BROAD_ONLY": sub[sub["has_l1_map"] & (~sub["in_l3_pool"])],
        }
        res = eval_signals_table(sub, make_specs(sub), ctrl)
        res.to_csv(OUT / f"mw_matrix_{tag}.csv", index=False)
        res_w = res.copy()
        res_w.insert(0, "width", tag)
        width_rows.append(res_w)
        print(f"Saved mw_matrix_{tag}.csv (near-miss N={len(sub)})")
    pd.concat(width_rows, ignore_index=True).to_csv(OUT / "mw_all_widths_combined.csv", index=False)

    # BONUS stock_wave_elo rescue test on 8pct and 10pct (especially Broad_L1 & Broad_Only!)
    elo_specs_out = []
    for pct, tag in [(0.08, "8pct"), (0.10, "10pct")]:
        sub = tpool.loc[build_near_pct(tpool, pct)].copy()
        ctrl = {"ELO_ALL": sub, "ELO_BROAD": sub[sub["has_l1_map"]], "ELO_NONL3": sub[~sub["in_l3_pool"]]}
        mw_masks = [
            ("Any", pd.Series(True, index=sub.index)),
            ("MW1_C1_T1_5d_B1", sub["mw1_c1_t1_5d_b1"]),
            ("MW1_C1_0925_5d_B1", sub["mw1_c1_0925_5d_b1"]),
            ("MW1_RD082_0925_5d_B1", sub["mw1_rd082_0925_5d_b1"]),
            ("MW2_Strk3_R2d_B1", sub["mw2_strk3_r2d_b1"]),
            ("MW2_Cnt5_T3_ge3_B1", sub["mw2_cnt5_t3_ge3_b1"]),
            ("REF_P5d_T1_B1", sub["ref_p5d_t1_b1"]),
            ("MW4_ZhuSheng_B1", sub["mw4_zhusheng_l1"]),
        ]
        elo_specs = []
        for mname, mm in mw_masks:
            mm_nonl3 = mm & (~sub["in_l3_pool"])
            for ename, em in [
                ("All", pd.Series(True, index=sub.index)),
                ("Elo_T1", sub["elo_t1"]),
                ("Elo_T1T2", sub["elo_t1t2"]),
                ("Elo_RkL2_le10", sub["elo_rk_l2_le10"]),
                ("Elo_RkL2_le20", sub["elo_rk_l2_le20"]),
                ("Elo_Score_ge50", sub["elo_score_ge50"]),
                ("Elo_WeRk_le10", sub["elo_we_rk_le10"]),
                ("Elo_Proven", sub["elo_proven"]),
            ]:
                elo_specs.append(("ELO_BROAD" if mname != "Any" else "ELO_ALL", f"{mname}__{ename}", mm & em))
                if mname in ("MW1_C1_T1_5d_B1", "MW1_RD082_0925_5d_B1", "MW2_Strk3_R2d_B1", "REF_P5d_T1_B1"):
                    elo_specs.append(("ELO_NONL3", f"NonL3_{mname}__{ename}", mm_nonl3 & em))
        edf = eval_signals_table(sub, elo_specs, ctrl)
        edf.insert(0, "width", tag)
        elo_specs_out.append(edf)
    pd.concat(elo_specs_out, ignore_index=True).to_csv(OUT / "panel_elo_rescue.csv", index=False)

    # Per-strategy breakdown at 8pct & 10pct for key MW signals
    ps_rows = []
    key_sigs = [
        "ref_today_t1_ta", "ref_p5d_t1_ta", "mw1_c1_t1_5d_ta", "mw1_c1_0925_d0_ta",
        "mw1_c1_0925_5d_ta", "mw1_rd082_0925_d0_ta", "mw1_rd082_0925_5d_ta",
        "mw2_strk2_r2d_ta", "mw2_strk3_r2d_ta", "mw2_cnt5_t3_ge3_ta",
        "mw3_p5t2_ma10wave_ta", "mw3_c1_5d_ma10wave_ta", "mw1_c1_t1_5d_b1",
        "mw1_rd082_0925_5d_b1", "mw2_strk3_r2d_b1",
    ]
    for pct, tag in [(0.08, "8pct"), (0.10, "10pct")]:
        sub = tpool.loc[build_near_pct(tpool, pct)].copy()
        for sid, g in sub.groupby("sid"):
            for sig in key_sigs:
                s = g[g[sig].fillna(False)]
                if s.empty:
                    continue
                s25 = s[s["buy_date"] < "2026-01-01"]; s26 = s[s["buy_date"] >= "2026-01-01"]
                ps_rows.append({
                    "width": tag, "sid": sid, "signal": sig, "N": len(s),
                    "WR80": round(float((s["net_ret_080"] > 0).mean() * 100), 1),
                    "m80": round(float(s["net_ret_080"].mean() * 100), 2),
                    "m120": round(float(s["net_ret_120"].mean() * 100), 2),
                    "IS25_N": len(s25), "IS25_m80": round(float(s25["net_ret_080"].mean() * 100), 2) if len(s25) else np.nan,
                    "OOS26_N": len(s26), "OOS26_m80": round(float(s26["net_ret_080"].mean() * 100), 2) if len(s26) else np.nan,
                })
    pd.DataFrame(ps_rows).to_csv(OUT / "panel_per_strategy.csv", index=False)

    # Dedicated s_1to2 weak-open -15 waiver & relaxation test on raw_1to2.pkl (2025+)
    r12_un = r12_tag[(~r12_tag["pass_s45_base"]) & np.isfinite(r12_tag["net_ret_080"])].copy()
    r12_specs = []
    sub_defs = [
        ("Waive_fq_neg15", (r12_un["f_q_pen"] == -15) & (r12_un["s45_margin"] + 15.0 >= 0)),
        ("Waive_fq_any", (r12_un["f_q_pen"] < 0) & (r12_un["s45_margin"] - r12_un["f_q_pen"] >= 0)),
        ("OpenLt31_m15", (r12_un["open_pct"] < 0.031) & (r12_un["s45_margin"] >= -15)),
        ("OpenLt31_m36", (r12_un["open_pct"] < 0.031) & (r12_un["s45_margin"] >= -36)),
        ("OpenLt31_m50", (r12_un["open_pct"] < 0.031) & (r12_un["s45_margin"] >= -50)),
        ("WeakAny_m36", ((r12_un["open_pct"] < 0.031) | (r12_un["f_q_pen"] < 0)) & (r12_un["s45_margin"] >= -36)),
        ("WeakAny_m50", ((r12_un["open_pct"] < 0.031) | (r12_un["f_q_pen"] < 0)) & (r12_un["s45_margin"] >= -50)),
        ("Unpass_m15", r12_un["s45_margin"] >= -15),
        ("Unpass_m24", r12_un["s45_margin"] >= -24),
        ("Unpass_m30", r12_un["s45_margin"] >= -30),
        ("Unpass_m36", r12_un["s45_margin"] >= -36),
        ("Unpass_m50", r12_un["s45_margin"] >= -50),
    ]
    r12_mw_cols = [
        ("ALL", pd.Series(True, index=r12_un.index)),
        ("MW1_C1_T1_5d_TA", r12_un["mw1_c1_t1_5d_ta"]),
        ("MW1_C1_T1_5d_L3", r12_un["mw1_c1_t1_5d_l3"]),
        ("MW1_C1_T1_5d_B1", r12_un["mw1_c1_t1_5d_b1"]),
        ("MW1_C1_0925_5d_B1", r12_un["mw1_c1_0925_5d_b1"]),
        ("MW1_RD082_0925_5d_B1", r12_un["mw1_rd082_0925_5d_b1"]),
        ("MW2_Strk2_R2d_B1", r12_un["mw2_strk2_r2d_b1"]),
        ("MW2_Strk3_R2d_B1", r12_un["mw2_strk3_r2d_b1"]),
        ("MW2_Cnt5_T3_ge3_B1", r12_un["mw2_cnt5_t3_ge3_b1"]),
        ("MW3_P5T2_MA10_B1", r12_un["mw3_p5t2_ma10wave_b1"]),
        ("MW4_ZS_B1", r12_un["mw4_zhusheng_l1"]),
        ("REF_P5d_T1_TA", r12_un["ref_p5d_t1_ta"]),
        ("REF_P5d_T1_B1", r12_un["ref_p5d_t1_b1"]),
        ("EloT1T2_and_MW1C1_5d_B1", r12_un["elo_t1t2"] & r12_un["mw1_c1_t1_5d_b1"]),
    ]
    for snm, sm in sub_defs:
        for mnm, mm in r12_mw_cols:
            r12_specs.append((snm, f"{snm}__{mnm}", sm & mm))
    r12_ctrl = {snm: r12_un.loc[sm] for snm, sm in sub_defs}
    r12_res = eval_signals_table(r12_un, r12_specs, r12_ctrl)
    r12_res.to_csv(OUT / "panel_1to2_waiver_mw.csv", index=False)

    print(f"Done step1 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
