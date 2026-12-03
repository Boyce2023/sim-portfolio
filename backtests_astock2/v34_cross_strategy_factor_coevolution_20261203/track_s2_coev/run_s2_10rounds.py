#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s2_10rounds.py — Skeleton-Preserving 10-Round Three-Split Co-Evolution for 轮动 (S2).
Addresses the zero-fin gap where S2_ZF_Base lost ROE/PE protection against exhausted high-turnover
microcaps, while strictly avoiding hard top-K hot-sector gates that kill stealth dark horses.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_V34 = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_V34))
sys.path.insert(0, str(OUT_DIR))

import v3_coev_factor_bridge as br  # noqa: E402
from step1_s2_is_anatomy import add_s2_second_order_factors  # noqa: E402

assert "yfinance" not in sys.modules


def compute_s2_scorecard(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    x = df if "d10_s2_anti_lhasa_exhaust" in df.columns else add_s2_second_order_factors(df)[0]
    n = len(x)

    def g(col: str, dv: float = 0.0) -> np.ndarray:
        if col not in x.columns:
            return np.full(n, dv, dtype=np.float64)
        return np.nan_to_num(pd.to_numeric(x[col], errors="coerce").to_numpy(np.float64), nan=dv)

    # 1. Base S2 early-wave skeleton: score_zf_base ranges 71..90 -> smooth 50..74
    sc_base = 50.0 + 1.25 * (g("score_zf_base", 71.0) - 71.0)

    # 2. Borrowed E2 (缩量二波): stealth dark-horse wake + abnormal vol headroom + shrink pullback + lockup
    wake = g("d10_coev_s2_stealth_wake", 0.0)
    hr10_m = g("d2_hr10_min10", 0.4); hr30b = g("d2_hr30_bench_pit", 1.2)
    rt = g("d1_real_turn", 10.0); rt20 = g("d1_real_turn_20d", 8.0)
    shrk = g("d10_s2_shrink_pull_wake", 0.0)
    p_e2 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_e2", 0.0) > 0:
        w = cfg["w_e2"]
        p_e2 = w * (
            np.where(wake >= 0.45, 5.5, np.where(wake >= 0.25, 3.0, np.where(wake >= 0.12, 1.2, 0.0)))
            + np.where((hr10_m >= 0.55) & (hr30b >= 1.50), 3.5, np.where(hr10_m >= 0.35, 1.5, 0.0))
            + np.where((rt > 0) & (rt <= 7.5) & (rt20 <= 6.5), 3.0, np.where(rt <= 11.5, 1.2, 0.0))
            + np.where(shrk >= 0.08, 2.0, np.where(shrk >= 0.03, 0.8, 0.0))
        )

    # 3. Borrowed E3 (20cm补涨): real float institutional scale + LHB inst minus Lhasa + turnover efficiency
    rfm = g("d1_real_fmv_yi", 35.0); lhb_im = g("d4_lhb_inst_minus_lhasa", 0.0)
    eff = g("d3_ret_per_turn_x_clv", 0.0); lhb_org5 = g("d4_lhb_org_net_yi_5d", 0.0)
    p_e3 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_e3", 0.0) > 0:
        w = cfg["w_e3"]
        p_e3 = w * (
            np.where(rfm >= 65.0, 4.5, np.where(rfm >= 40.0, 2.8, np.where(rfm >= 28.0, 1.0, 0.0)))
            + np.where((lhb_im > 0.05) | (lhb_org5 >= 0.20), 3.5, np.where(lhb_im > 0.0, 1.8, 0.0))
            + np.where(eff >= 0.012, 2.0, np.where(eff >= 0.005, 0.8, 0.0))
        )

    # 4. Borrowed S1/S3/S4 (政策/主升浪/美股映射): sector bottom inflection + inst3 + US60 scissor + calm margin base
    bot = g("d5_sw2_bottom_inflect", 0.0); i3 = g("d5_k_inst3_t1", 0.0); gold = g("d5_k_gold_20d_t1", 0.0)
    us60 = g("d7_us_s4_scissor60", 0.0); rzye = g("d8_rzye_yi", 0.0)
    p_s134 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_s134", 0.0) > 0:
        w = cfg["w_s134"]
        p_s134 = w * (
            np.where((bot > 0.5) & (i3 >= 0.0), 3.0, np.where(gold > 0.5, 1.8, 0.0))
            + np.where(us60 >= 0.15, 2.5, np.where(us60 >= 0.03, 1.0, 0.0))
            + np.where(rzye >= 4.0, 2.0, np.where(rzye >= 1.5, 0.8, 0.0))
        )

    # 5. Anti-Indicator Penalties (反指排雷: 高换手/拉萨/KPL热榜拥挤/逼近异动/高位过热/小微脆票/监管S5a)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0); surf = g("d4_lhb_oneday_surf_trap", 0.0)
    kpl20 = g("d6_kpl_in20d_cnt", 0.0); zt20 = g("d3_zt_cnt_20d", 0.0); r60 = g("d3_r60", 0.0)
    hr10 = g("d2_hr10_pit", 0.6); intra60 = g("d5_intra_sw2_r60", 0.5)
    p180 = g("d2_pos180", 0.5); amtr = g("d1_amtr20", 1.0); upsh1 = g("d2_upsh1", 0.2)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0); bad30 = g("d8_bad_notice_30d_cnt", 0.0); s5a = g("d9_s5a_strict", 0.0)
    sw2_rk = g("d5_sw2_d20_rk", 0.5)

    anti_raw = np.zeros(n, dtype=np.float64)
    if cfg.get("w_anti", 0.0) > 0:
        wa = cfg["w_anti"]
        anti_raw = -wa * (
            np.where(rt >= 22.0, 14.0, np.where(rt >= 14.5, 7.5, np.where(rt20 >= 12.0, 4.0, 0.0)))
            + np.where(lhasa10 >= 0.15, 10.0, np.where(lhasa10 >= 0.07, 5.5, 0.0))
            + np.where(surf > 0.5, 6.0, 0.0)
            + np.where(kpl20 >= 3.0, 6.5, np.where(kpl20 >= 1.0, 3.0, 0.0))
            + np.where((zt20 >= 2.0) | (hr10 < 0.35), 6.5, 0.0)
            + np.where((r60 >= 0.40) | ((intra60 >= 0.88) & (sw2_rk >= 0.82)), 5.0, 0.0)
            + np.where(((p180 >= 0.78) & (amtr >= 2.2)) | (upsh1 >= 0.38), 5.5, 0.0)
            + np.where(rfm < 28.0, 5.5, np.where(rfm < 38.0, 2.0, 0.0))
            + np.where((reg30 >= 1.0) | (bad30 >= 1.0) | (s5a > 0.5), 7.0, 0.0)
        )

    pos_raw = sc_base + p_e2 + p_e3 + p_s134
    keep_cols = [c for c in ("date", "ti", "j", "j_sub", "ticker", "code", "sw2", "macro_gate", "fwd_buyable", "fwd_ret",
                             "score_zf_base", "s2_tie_orig", "d1_is_20cm", "d1_real_fmv_yi", "d5_sw2_dd120", "d5_sw2_d20_rk", "d9_mkt_ew_r10") if c in x.columns]
    out = x[keep_cols].copy()
    out["sc_s2_pos"] = np.clip(pos_raw, 0.0, 99.5)
    out["sc_s2_anti"] = anti_raw
    out["sc_s2_coev"] = np.clip(pos_raw + anti_raw, 0.0, 99.5)
    out["s2_tie_coev"] = 0.65 * g("s2_tie_orig", 0.0) + 0.35 * np.clip(wake, 0.0, 1.5)
    return out


def run_10_rounds() -> None:
    df_full, sh = br.load_single_track_assets("S2")
    df_full, _ = add_s2_second_order_factors(df_full)
    df_iv = df_full[df_full["date"] <= br.VAL_END].copy().reset_index(drop=True)  # ZERO VAULT!

    rounds_spec = [
        ("R1_Skeleton_ZF_78eq", dict(w_e2=0.0, w_e3=0.0, w_s134=0.0, w_anti=0.0), 59.0, "Base S2_ZF skeleton mapped ~50-74 (equiv score_zf>=78)"),
        ("R2_Add_E2_StealthWake", dict(w_e2=1.0, w_e3=0.0, w_s134=0.0, w_anti=0.0), 65.0, "Inject E2 stealth_wake + hr10/hr30 headroom + real_turn<=7.5 + shrink_pull"),
        ("R3_Add_E3_MV_LHB_VAL1", dict(w_e2=1.0, w_e3=1.0, w_s134=0.0, w_anti=0.0), 70.0, "Inject E3 real_fmv>=40/65 + LHB inst-Lhasa + turn_eff (VAL checkpoint 1)"),
        ("R4_Add_S134_Inflect_US", dict(w_e2=1.0, w_e3=1.0, w_s134=1.0, w_anti=0.0), 73.0, "Inject S1 bottom_inflect + S4 US60 scissor + rzye capacity proxy"),
        ("R5_Add_Anti_Traps", dict(w_e2=1.0, w_e3=1.0, w_s134=1.0, w_anti=1.0), 72.0, "Activate anti-indicators (high real_turn, Lhasa, KPL20 crowd, r60/redline, microcap, reg/S5a)"),
        ("R6_Tune_Amplify_VAL2", dict(w_e2=1.15, w_e3=1.05, w_s134=0.9, w_anti=1.15), 73.5, "Test heavier E2/anti weighting -> IS slipped 1.127x->1.023x (VAL checkpoint 2)"),
        ("R7_Test_Restore_Bal", dict(w_e2=1.0, w_e3=1.0, w_s134=1.0, w_anti=1.0), 74.0, "Restore balanced 1.0 weights across E2/E3/S134/Anti on plateau center thr=74"),
        ("R8_Cliff_Check_Thr78", dict(w_e2=1.0, w_e3=1.0, w_s134=1.0, w_anti=1.0), 78.0, "Check thr=78 (1.689x IS) vs 79/80 dropoff (1.135x/0.732x) -> reject cliff"),
        ("R9_Lock_PreVault_VAL3", dict(w_e2=1.0, w_e3=1.0, w_s134=1.0, w_anti=1.0), 74.0, "Lock plateau-stable champion (1.0/1.0/1.0/1.0, thr=74.0) pre-VAULT (VAL checkpoint 3)"),
    ]

    ledger = []
    for rname, cfg, thr, note in rounds_spec:
        scored = compute_s2_scorecard(df_iv, cfg)
        check_val = ("VAL" in rname)
        _, s_is = br.simulate_single_slot(scored, sh, "sc_s2_coev", thr, 10, 30.0, "B", "s2_tie_coev", True, 0, False, br.IS_START, br.IS_END, br.IS_END)
        _, s_21 = br.simulate_single_slot(scored, sh, "sc_s2_coev", thr, 10, 30.0, "B", "s2_tie_coev", True, 0, False, "2021-01-01", "2021-12-31", br.IS_END)
        _, s_22 = br.simulate_single_slot(scored, sh, "sc_s2_coev", thr, 10, 30.0, "B", "s2_tie_coev", True, 0, False, "2022-01-01", "2022-12-31", br.IS_END)
        _, s_23 = br.simulate_single_slot(scored, sh, "sc_s2_coev", thr, 10, 30.0, "B", "s2_tie_coev", True, 0, False, "2023-01-01", "2023-12-31", br.IS_END)
        m_is = (scored["date"] >= br.IS_START) & (scored["date"] <= br.IS_END) & (scored["macro_gate"] == 1)
        mono_is = br.compute_bin_monotonicity(scored, "sc_s2_coev", m_is)
        rec = {"round": rname, "thr": thr, "note": note, "IS": s_is, "IS_21_22_23": [s_21["mult"], s_22["mult"], s_23["mult"]],
               "IS_spearman": mono_is["spearman_r"], "IS_bins": mono_is["bins"]}
        if check_val:
            _, s_vr = br.simulate_single_slot(scored, sh, "sc_s2_coev", thr, 10, 30.0, "B", "s2_tie_coev", True, 0, False, br.VAL_START, br.VAL_END, br.VAL_END, False)
            _, s_vx = br.simulate_single_slot(scored, sh, "sc_s2_coev", thr, 10, 30.0, "B", "s2_tie_coev", True, 0, False, br.VAL_START, br.VAL_END, br.VAL_END, True)
            rec["VAL_RAW"] = s_vr; rec["VAL_EX924"] = s_vx
        ledger.append(rec)
        vstr = f" | VAL_EX924={rec['VAL_EX924']['mult']}x({rec['VAL_EX924']['n_trades']}t)" if check_val else ""
        print(f"{rname}: IS={s_is['mult']}x({s_is['n_trades']}t,wr={s_is['win_rate_pct']}%,mdd={s_is['mdd_pct']}%,21-23={rec['IS_21_22_23']},rho={mono_is['spearman_r']}){vstr}")

    champ_cfg = dict(w_e2=1.0, w_e3=1.0, w_s134=1.0, w_anti=1.0)
    champ_thr = 74.0

    # --- ROUND 10: SINGLE VAULT UNBOXING + FULL AUDIT ---
    df_pre25 = df_full[df_full["date"] <= "2024-12-31"].copy()
    del df_iv
    gc.collect()
    scored_full = compute_s2_scorecard(df_full, champ_cfg)
    del df_full
    gc.collect()
    ev_champ = br.eval_full_d15_suite(scored_full, sh, "sc_s2_coev", champ_thr, 10, "s2_tie_coev", 0, False, open_vault=True)
    ev_zf78 = br.eval_full_d15_suite(scored_full, sh, "score_zf_base", 78.0, 10, "s2_tie_orig", 0, False, open_vault=True)
    ev_zf85 = br.eval_full_d15_suite(scored_full, sh, "score_zf_base", 85.0, 10, "s2_tie_orig", 0, False, open_vault=True)
    ablation = br.run_anti_ablation_and_slices(scored_full, sh, "sc_s2_pos", "sc_s2_anti", "sc_s2_coev", champ_thr, 10, "s2_tie_coev", 0, False, open_vault=True)

    plateau = {}
    for pt in (60.0, 65.0, 70.0, 72.0, 74.0, 76.0, 80.0, 84.0):
        ep = br.eval_full_d15_suite(scored_full, sh, "sc_s2_coev", pt, 10, "s2_tie_coev", 0, False, open_vault=True)
        plateau[str(pt)] = {
            "IS_mult": ep["IS"]["mult"], "IS_n": ep["IS"]["n_trades"],
            "VAL_EX924_mult": ep["VAL_EX924"]["mult"], "VAL_EX924_n": ep["VAL_EX924"]["n_trades"],
            "VAULT_mult": ep["VAULT"]["mult"], "VAULT_n": ep["VAULT"]["n_trades"],
            "FULL_mult": ep["FULL_30BPS"]["mult"], "FULL_mdd": ep["FULL_30BPS"]["mdd_pct"],
        }

    m_is = (scored_full["date"] >= br.IS_START) & (scored_full["date"] <= br.IS_END) & (scored_full["macro_gate"] == 1)
    m_oos = (scored_full["date"] >= br.VAL_START) & (scored_full["macro_gate"] == 1)
    mono_is = br.compute_bin_monotonicity(scored_full, "sc_s2_coev", m_is)
    mono_oos = br.compute_bin_monotonicity(scored_full, "sc_s2_coev", m_oos)
    t_full = ev_champ.pop("trades_full")
    t_full.to_csv(OUT_DIR / "trades_best.csv", index=False)
    for ev_d in (ev_zf78, ev_zf85): ev_d.pop("trades_full", None)
    for k_ab in ("pos_only", "pos_plus_anti"): ablation[k_ab].pop("trades_full", None)
    del scored_full, t_full
    gc.collect()
    trunc = br.verify_20241231_truncation_parity("S2", lambda d: compute_s2_scorecard(d, champ_cfg), "sc_s2_coev", champ_thr, 10, df_pre25, sh, 0, False, "s2_tie_coev")
    del df_pre25
    gc.collect()
    prod_ref = br.load_v33_prod_reference(sh).get("S2_Prod", {})

    summary = {
        "strategy_cn": "轮动", "strategy_code": "S2_CoEv", "peak_rss_mb": br.rss_mb(), "locked_thr": champ_thr,
        "scorecard": {
            "base_skeleton": "50.0 + 1.25*(score_zf_base - 71.0)",
            "positive_borrowed": [
                "缩量二波(E2): d10_coev_s2_stealth_wake (+5.5/+3.0/+1.2), d2_hr10_min10 & hr30_bench (+3.5/+1.5), d1_real_turn<=7.5&rt20<=6.5 (+3.0/+1.2), d10_s2_shrink_pull_wake (+2.0/+0.8)",
                "20cm补涨(E3): d1_real_fmv_yi>=65/40/28 (+4.5/+2.8/+1.0), d4_lhb_inst_minus_lhasa (+3.5/+1.8), d3_ret_per_turn_x_clv (+2.0/+0.8)",
                "政策(S1)+美股映射(S4): d5_sw2_bottom_inflect & inst3 (+3.0/+1.8), d7_us_s4_scissor60 (+2.5/+1.0), d8_rzye_yi (+2.0/+0.8)",
            ],
            "anti_indicators": [
                "d1_real_turn>=22/14.5 or rt20>=12 (-14.0/-7.5/-4.0)", "d4_lhb_lhasa_max_10d>=0.15/0.07 (-10.0/-5.5)",
                "d4_lhb_oneday_surf_trap (-6.0)", "d6_kpl_in20d_cnt>=3/1 反KPL拥挤 (-6.5/-3.0)",
                "d3_zt_cnt_20d>=2 or hr10<0.35 (-6.5)", "d3_r60>=0.40 or sw2过热拥挤 (-5.0)",
                "高位爆量滞涨/长上影 (-5.5)", "小微高脆 d1_real_fmv_yi<28 (-5.5/-2.0)", "监管/减持/S5a (-7.0)",
            ],
        },
        "rounds_ledger": ledger, "S2_CoEv": ev_champ, "S2_ZF_Base_78": ev_zf78, "S2_ZF_Base_85": ev_zf85,
        "S2_Prod_Ref": prod_ref, "ablation_pos_vs_anti": ablation, "plateau_20pct": plateau,
        "monotonicity": {"IS": mono_is, "OOS_VAL_VAULT": mono_oos}, "truncation_20241231": trunc,
        "d15_checks": {"ex3_full": ev_champ["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": ev_champ["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ROUND 10 VAULT UNBOXING SUMMARY (轮动 S2_CoEv vs Baselines) ===")
    for lbl, ev in [("S2_CoEv(74)", ev_champ), ("S2_ZF_Base(78)", ev_zf78), ("S2_ZF_Base(85)", ev_zf85)]:
        print(f"{lbl:16s} | IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%) | VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t) | VAULT={ev['VAULT']['mult']}x({ev['VAULT']['n_trades']}t) | FULL={ev['FULL_30BPS']['mult']}x(mdd={ev['FULL_30BPS']['mdd_pct']}%,120bps={ev['FULL_120BPS']['mult']}x,ex3={ev['FULL_30BPS']['ex3_mult']}x,ew={ev['FULL_30BPS']['ew_mean_pct']}%,csi_ex={ev['FULL_30BPS']['excess_csi300_pct']}%) | ModeA={ev['FULL_MODE_A']['mult']}x")
    print("S2_Prod_Ref:", {k: (v["mult"], v["n_trades"]) for k, v in prod_ref.items() if isinstance(v, dict)})
    print("Ablation Pos-Only vs Pos+Anti FULL:", ablation["pos_only"]["FULL_30BPS"]["mult"], "vs", ablation["pos_plus_anti"]["FULL_30BPS"]["mult"], "| IS:", ablation["pos_only"]["IS"]["mult"], "vs", ablation["pos_plus_anti"]["IS"]["mult"], "| VAULT:", ablation["pos_only"]["VAULT"]["mult"], "vs", ablation["pos_plus_anti"]["VAULT"]["mult"])
    print("Plateau:", plateau)
    print("Monotonicity IS rho=", mono_is["spearman_r"], "OOS rho=", mono_oos["spearman_r"], "Trunc=", trunc["passed"], "RSS=", br.rss_mb())


if __name__ == "__main__":
    run_10_rounds()
