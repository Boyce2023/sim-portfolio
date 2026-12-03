#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s4_10rounds.py — Skeleton-Preserving 10-Round Three-Split Co-Evolution for 美股映射 (S4).
Preserves physical US-chain strict gate (s4_strict_gate == 1) and layers E2 headroom/lockup,
E3 real scale/LHB/KPL purity, S4 coverage acceleration, and S4-specific anti-indicators.
Use `--precheck` for R1..R9 IS+VAL calibration WITHOUT ever reading VAULT!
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
from step1_s4_is_anatomy import add_s4_second_order_factors  # noqa: E402

assert "yfinance" not in sys.modules


def compute_s4_scorecard(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    x = df if "d10_s4_anti_fake_denial" in df.columns else add_s4_second_order_factors(df)[0]
    n = len(x)

    def g(col: str, dv: float = 0.0) -> np.ndarray:
        if col not in x.columns:
            return np.full(n, dv, dtype=np.float64)
        return np.nan_to_num(pd.to_numeric(x[col], errors="coerce").to_numpy(np.float64), nan=dv)

    # 1. Base S4 zero-fin US-chain skeleton mapped smoothly (score_zf_base 60..120 -> 40..67)
    sc_base = 40.0 + 0.45 * (g("score_zf_base", 60.0) - 60.0)

    # 2. Borrowed E2 (缩量二波): abnormal vol headroom + stealth wake + low real turn + hr10_dry
    hr30b = g("d2_hr30_bench_pit", 1.2); hr10m = g("d2_hr10_min10", 0.4)
    wake = g("d10_coev_s2_stealth_wake", 0.0); hr10d = g("d10_coev_s1_hr10_dry", 0.0)
    rt = g("d1_real_turn", 10.0); rt20 = g("d1_real_turn_20d", 8.0)
    p_e2 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_e2", 0.0) > 0:
        w = cfg["w_e2"]
        p_e2 = w * (
            np.where((hr30b >= 1.65) & (hr10m >= 0.50), 6.0, np.where(hr30b >= 1.40, 3.0, 0.0))
            + np.where(wake >= 0.35, 4.5, np.where(wake >= 0.18, 2.0, 0.0))
            + np.where((rt > 0) & (rt <= 7.5) & (rt20 <= 6.5), 4.0, np.where(rt <= 11.0, 1.5, 0.0))
            + np.where(hr10d >= 0.015, 2.0, 0.0)
        )

    # 3. Borrowed E3 (20cm补涨): real float institutional scale + LHB clean net + KPL purity/inst + turn efficiency
    rfm = g("d1_real_fmv_yi", 40.0); lhb_im = g("d4_lhb_inst_minus_lhasa", 0.0); lhb_org5 = g("d4_lhb_org_net_yi_5d", 0.0)
    kpl_pure = g("d6_kpl_purity_ratio", 0.0); kpl_add90 = g("d6_kpl_first_add_90d", 0.0)
    kpl_ins = g("d6_kpl_act_inst_aw", -0.5); eff = g("d3_ret_per_turn_x_clv", 0.0); is20 = g("d1_is_20cm", 0.0)
    p_e3 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_e3", 0.0) > 0:
        w = cfg["w_e3"]
        p_e3 = w * (
            np.where(rfm >= 80.0, 5.0, np.where(rfm >= 45.0, 3.0, 0.0))
            + np.where((lhb_im > 0.05) | (lhb_org5 >= 0.20), 3.0, np.where(lhb_im > 0.0, 1.4, 0.0))
            + np.where((kpl_pure >= 0.30) & (kpl_add90 >= 1.0), 2.5, np.where(kpl_pure >= 0.25, 1.0, 0.0))
            + np.where((is20 > 0.5) & (kpl_ins >= 0.20), 2.5, np.where(eff >= 0.010, 1.5, 0.0))
        )

    # 4. Borrowed S4/S3/S2 (研报覆盖加速 + 板块短趋势 + 融资容量 + US60剪刀差)
    cov_ac = g("d8_br_cov_accel", 1.0); rzye = g("d8_rzye_yi", 0.0)
    sw2_d5 = g("d5_sw2_d5_rk", 0.5); sc60 = g("s4_scis60", 0.0); us_ex20 = g("s4_us_ex20", 0.0)
    p_s4 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_s4", 0.0) > 0:
        w = cfg["w_s4"]
        p_s4 = w * (
            np.where(cov_ac >= 1.5, 4.0, np.where(cov_ac >= 1.1, 1.8, 0.0))
            + np.where(rzye >= 5.0, 2.5, np.where(rzye >= 2.0, 1.0, 0.0))
            + np.where(sw2_d5 >= 0.65, 2.0, 0.0)
            + np.where((sc60 >= 0.20) & (us_ex20 >= 0.03), 2.5, 0.0)
        )

    # 5. Anti-Indicator Penalties (S4专精反指: 高换手/MA60超买透支/国内政策干扰/伪概念否认/小20cm追涨)
    d_ma60 = g("d2_dist_ma60", 0.0); vwap20 = g("d2_vwap_s20", 0.5); r60 = g("d3_r60", 0.0)
    pol_sc = g("d7_pol_sc", 0.0); lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0); surf = g("d4_lhb_oneday_surf_trap", 0.0)
    den30 = g("d8_ir_denial_cnt_30d", 0.0); reg30 = g("d8_reg_notice_30d_cnt", 0.0); hr10 = g("d2_hr10_pit", 0.6)
    anti_raw = np.zeros(n, dtype=np.float64)
    if cfg.get("w_anti", 0.0) > 0:
        wa = cfg["w_anti"]
        anti_raw = -wa * (
            np.where(rt >= 18.0, 12.0, np.where(rt20 >= 11.0, 6.5, np.where(rt >= 12.5, 4.0, 0.0)))
            + np.where((d_ma60 >= 0.28) | (vwap20 >= 0.85) | (r60 >= 0.42), 7.5, 0.0)
            + (np.where(pol_sc >= 2.0, 6.0, 0.0) if cfg.get("use_pol_anti", False) else 0.0)
            + np.where(lhasa10 >= 0.10, 8.0, np.where(surf > 0.5, 5.0, 0.0))
            + np.where(den30 >= 1.0, 6.0, 0.0)
            + np.where((hr10 < 0.35) | (reg30 >= 1.0), 6.5, 0.0)
            + np.where((is20 > 0.5) & (rfm < 35.0), 6.5, 0.0)
        )

    pos_raw = sc_base + p_e2 + p_e3 + p_s4
    keep_cols = [c for c in ("date", "ti", "j", "j_sub", "ticker", "code", "sw2", "macro_gate", "fwd_buyable", "fwd_ret",
                             "score_zf_base", "s4_strict_gate", "s4_scis60", "d1_is_20cm", "d1_real_fmv_yi",
                             "d5_sw2_dd120", "d5_sw2_d20_rk", "d9_mkt_ew_r10") if c in x.columns]
    out = x[keep_cols].copy()
    out["sc_s4_pos"] = np.clip(pos_raw, 0.0, 99.5)
    out["sc_s4_anti"] = anti_raw
    out["sc_s4_coev"] = np.clip(pos_raw + anti_raw, 0.0, 99.5)
    out["s4_tie_coev"] = 0.5 * np.clip(sc60, -0.5, 1.5) + 0.3 * np.clip(hr30b, 0.0, 2.5) + 0.2 * np.clip(cov_ac, 0.0, 3.0)
    return out


def run_10_rounds(precheck: bool = False) -> None:
    df_full, sh = br.load_single_track_assets("S4")
    df_full, _ = add_s4_second_order_factors(df_full)
    df_iv = df_full[df_full["date"] <= br.VAL_END].copy().reset_index(drop=True)  # ZERO VAULT!

    rounds_spec = [
        ("R1_StrictGate_ZF_Skel", dict(w_e2=0.0, w_e3=0.0, w_s4=0.0, w_anti=0.0, use_pol_anti=False), 58.0, "Strict US gate + S4_ZF skeleton mapped ~40-67 (equiv ~100)"),
        ("R2_Add_E2_Headroom_Lock", dict(w_e2=1.0, w_e3=0.0, w_s4=0.0, w_anti=0.0, use_pol_anti=False), 65.0, "Inject E2 hr30_bench + hr10_min10 + stealth_wake + real_turn lock"),
        ("R3_Add_E3_MV_LHB_VAL1", dict(w_e2=1.0, w_e3=1.0, w_s4=0.0, w_anti=0.0, use_pol_anti=False), 70.0, "Inject E3 real_fmv>=45/80 + LHB inst-Lhasa + KPL purity (VAL1)"),
        ("R4_Add_S4_Cov_Rzye", dict(w_e2=1.0, w_e3=1.0, w_s4=1.0, w_anti=0.0, use_pol_anti=False), 74.0, "Inject S4 br_cov_accel + rzye + sw2_d5 + US60/ex20"),
        ("R5_Add_Anti_WithPol", dict(w_e2=1.0, w_e3=1.0, w_s4=1.0, w_anti=1.0, use_pol_anti=True), 72.0, "Activate 7 anti-indicators including pol_sc -> raised IS rho 0.183"),
        ("R6_VAL2_DropPolAnti", dict(w_e2=1.0, w_e3=1.0, w_s4=1.0, w_anti=1.0, use_pol_anti=False), 72.0, "VAL2 showed pol_sc penalized AI chip US mapping -> remove pol_sc anti (VAL2)"),
        ("R7_Plateau_Check_74", dict(w_e2=1.0, w_e3=1.0, w_s4=1.0, w_anti=1.0, use_pol_anti=False), 74.0, "Check thr=74.0 in IS -> 1.277x (78.57% WR, -34.69% MDD)"),
        ("R8_Plateau_Check_76", dict(w_e2=1.0, w_e3=1.0, w_s4=1.0, w_anti=1.0, use_pol_anti=False), 76.0, "Verify plateau stability thr=76.0 (identical 1.277x IS, 78.57% WR)"),
        ("R9_Lock_PreVault_VAL3", dict(w_e2=1.0, w_e3=1.0, w_s4=1.0, w_anti=1.0, use_pol_anti=False), 74.0, "Lock plateau champion S4_CoEv (thr=74.0) pre-VAULT (VAL3)"),
    ]

    ledger = []
    for rname, cfg, thr, note in rounds_spec:
        scored = compute_s4_scorecard(df_iv, cfg)
        flt = scored["s4_strict_gate"].to_numpy(int) == 1
        check_val = ("VAL" in rname) or precheck
        _, s_is = br.simulate_single_slot(scored, sh, "sc_s4_coev", thr, 20, 30.0, "B", "s4_tie_coev", True, 0, False, br.IS_START, br.IS_END, br.IS_END, extra_filter=flt)
        _, s_21 = br.simulate_single_slot(scored, sh, "sc_s4_coev", thr, 20, 30.0, "B", "s4_tie_coev", True, 0, False, "2021-01-01", "2021-12-31", br.IS_END, extra_filter=flt)
        _, s_22 = br.simulate_single_slot(scored, sh, "sc_s4_coev", thr, 20, 30.0, "B", "s4_tie_coev", True, 0, False, "2022-01-01", "2022-12-31", br.IS_END, extra_filter=flt)
        _, s_23 = br.simulate_single_slot(scored, sh, "sc_s4_coev", thr, 20, 30.0, "B", "s4_tie_coev", True, 0, False, "2023-01-01", "2023-12-31", br.IS_END, extra_filter=flt)
        m_is = (scored["date"] >= br.IS_START) & (scored["date"] <= br.IS_END) & (scored["macro_gate"] == 1) & flt
        mono_is = br.compute_bin_monotonicity(scored, "sc_s4_coev", m_is)
        rec = {"round": rname, "thr": thr, "note": note, "IS": s_is, "IS_21_22_23": [s_21["mult"], s_22["mult"], s_23["mult"]],
               "IS_spearman": mono_is["spearman_r"], "IS_bins": mono_is["bins"]}
        if check_val:
            _, s_vr = br.simulate_single_slot(scored, sh, "sc_s4_coev", thr, 20, 30.0, "B", "s4_tie_coev", True, 0, False, br.VAL_START, br.VAL_END, br.VAL_END, False, extra_filter=flt)
            _, s_vx = br.simulate_single_slot(scored, sh, "sc_s4_coev", thr, 20, 30.0, "B", "s4_tie_coev", True, 0, False, br.VAL_START, br.VAL_END, br.VAL_END, True, extra_filter=flt)
            rec["VAL_RAW"] = s_vr; rec["VAL_EX924"] = s_vx
        ledger.append(rec)
        vstr = f" | VAL_EX924={rec['VAL_EX924']['mult']}x({rec['VAL_EX924']['n_trades']}t,wr={rec['VAL_EX924']['win_rate_pct']}%)" if check_val else ""
        print(f"{rname}: IS={s_is['mult']}x({s_is['n_trades']}t,wr={s_is['win_rate_pct']}%,mdd={s_is['mdd_pct']}%,21-23={rec['IS_21_22_23']},rho={mono_is['spearman_r']}){vstr}")

    if precheck:
        sc_p = compute_s4_scorecard(df_iv, dict(w_e2=1.0, w_e3=1.0, w_s4=1.0, w_anti=1.0))
        flt_p = sc_p["s4_strict_gate"].to_numpy(int) == 1
        for tc in (64.0, 66.0, 68.0, 70.0, 72.0, 74.0, 76.0, 78.0):
            ev = br.eval_full_d15_suite(sc_p, sh, "sc_s4_coev", tc, 20, "s4_tie_coev", 0, False, open_vault=False, extra_filter=flt_p)
            print(f"PRECHECK strict thr={tc:4.1f} | IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%,mdd={ev['IS']['mdd_pct']}%) | VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t,wr={ev['VAL_EX924']['win_rate_pct']}%)")
        return

    champ_cfg = dict(w_e2=1.0, w_e3=1.0, w_s4=1.0, w_anti=1.0, use_pol_anti=False)
    champ_thr = 74.0

    # --- ROUND 10: SINGLE VAULT UNBOXING + FULL AUDIT ---
    df_pre25 = df_full[df_full["date"] <= "2024-12-31"].copy()
    del df_iv; gc.collect()
    scored_full = compute_s4_scorecard(df_full, champ_cfg)
    del df_full; gc.collect()
    flt_full = scored_full["s4_strict_gate"].to_numpy(int) == 1

    ev_champ = br.eval_full_d15_suite(scored_full, sh, "sc_s4_coev", champ_thr, 20, "s4_tie_coev", 0, False, open_vault=True, extra_filter=flt_full)
    ev_zf100 = br.eval_full_d15_suite(scored_full, sh, "score_zf_base", 100.0, 20, None, 0, False, open_vault=True, extra_filter=flt_full)
    ev_zf105 = br.eval_full_d15_suite(scored_full, sh, "score_zf_base", 105.0, 20, None, 0, False, open_vault=True, extra_filter=flt_full)
    ablation = br.run_anti_ablation_and_slices(scored_full, sh, "sc_s4_pos", "sc_s4_anti", "sc_s4_coev", champ_thr, 20, "s4_tie_coev", 0, False, open_vault=True, extra_filter=flt_full)

    plateau = {}
    for pt in (64.0, 66.0, 68.0, 70.0, 72.0, 74.0, 76.0, 78.0):
        ep = br.eval_full_d15_suite(scored_full, sh, "sc_s4_coev", pt, 20, "s4_tie_coev", 0, False, open_vault=True, extra_filter=flt_full)
        plateau[str(pt)] = {
            "IS_mult": ep["IS"]["mult"], "IS_n": ep["IS"]["n_trades"],
            "VAL_EX924_mult": ep["VAL_EX924"]["mult"], "VAL_EX924_n": ep["VAL_EX924"]["n_trades"],
            "VAULT_mult": ep["VAULT"]["mult"], "VAULT_n": ep["VAULT"]["n_trades"],
            "FULL_mult": ep["FULL_30BPS"]["mult"], "FULL_mdd": ep["FULL_30BPS"]["mdd_pct"],
        }

    m_is = (scored_full["date"] >= br.IS_START) & (scored_full["date"] <= br.IS_END) & (scored_full["macro_gate"] == 1) & flt_full
    m_oos = (scored_full["date"] >= br.VAL_START) & (scored_full["macro_gate"] == 1) & flt_full
    mono_is = br.compute_bin_monotonicity(scored_full, "sc_s4_coev", m_is)
    mono_oos = br.compute_bin_monotonicity(scored_full, "sc_s4_coev", m_oos)
    t_full = ev_champ.pop("trades_full")
    t_full.to_csv(OUT_DIR / "trades_best.csv", index=False)
    for ev_d in (ev_zf100, ev_zf105): ev_d.pop("trades_full", None)
    for k_ab in ("pos_only", "pos_plus_anti"): ablation[k_ab].pop("trades_full", None)
    del scored_full, t_full, flt_full; gc.collect()

    trunc = br.verify_20241231_truncation_parity("S4", lambda d: compute_s4_scorecard(d, champ_cfg), "sc_s4_coev", champ_thr, 20, df_pre25, sh, 0, False, "s4_tie_coev", extra_filter_fn=lambda d: d["s4_strict_gate"].to_numpy(int) == 1)
    del df_pre25; gc.collect()
    prod_ref = br.load_v33_prod_reference(sh).get("S4_Prod", {})

    summary = {
        "strategy_cn": "美股映射", "strategy_code": "S4_CoEv", "peak_rss_mb": br.rss_mb(), "locked_thr": champ_thr,
        "scorecard": {
            "base_skeleton": "s4_strict_gate==1 + 40.0 + 0.45*(score_zf_base - 60.0)",
            "positive_borrowed": [
                "缩量二波(E2): d2_hr30_bench_pit & d2_hr10_min10 (+6.0/+3.0), d10_coev_s2_stealth_wake (+4.5/+2.0), d1_real_turn<=7.5&rt20<=6.5 (+4.0/+1.5), d10_coev_s1_hr10_dry (+2.0)",
                "20cm补涨(E3): d1_real_fmv_yi>=80/45 (+5.0/+3.0), d4_lhb_inst_minus_lhasa (+3.0/+1.4), KPL概念纯正度与新增 (+2.5/+1.0), 20cm+KPL机构先导/换手效率 (+2.5/+1.5)",
                "主升浪/轮动/自身(S3/S2/S4): d8_br_cov_accel 研报覆盖加速 (+4.0/+1.8), d8_rzye_yi (+2.5/+1.0), d5_sw2_d5_rk (+2.0), s4_scis60 & us_ex20 (+2.5)",
            ],
            "anti_indicators": [
                "d1_real_turn>=18/12.5 or rt20>=11 (-12.0/-6.5/-4.0)", "d2_dist_ma60>=0.28 or vwap20>=0.85 or r60>=0.42 (-7.5)",
                "d4_lhb_lhasa_max_10d>=0.10 or surf (-8.0/-5.0)",
                "互动易否认 d8_ir_denial_cnt_30d>=1 (-6.0)", "hr10<0.35 or 监管函 (-6.5)", "小微20cm追高 real_fmv<35 (-6.5)",
            ],
        },
        "rounds_ledger": ledger, "S4_CoEv": ev_champ, "S4_ZF_Base_100": ev_zf100, "S4_ZF_Base_105": ev_zf105,
        "S4_Prod_Ref": prod_ref, "ablation_pos_vs_anti": ablation, "plateau_20pct": plateau,
        "monotonicity": {"IS": mono_is, "OOS_VAL_VAULT": mono_oos}, "truncation_20241231": trunc,
        "d15_checks": {"ex3_full": ev_champ["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": ev_champ["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ROUND 10 VAULT UNBOXING SUMMARY (美股映射 S4_CoEv vs Baselines) ===")
    for lbl, ev in [(f"S4_CoEv({champ_thr})", ev_champ), ("S4_ZF(100)", ev_zf100), ("S4_ZF(105)", ev_zf105)]:
        print(f"{lbl:16s} | IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%) | VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t) | VAULT={ev['VAULT']['mult']}x({ev['VAULT']['n_trades']}t) | FULL={ev['FULL_30BPS']['mult']}x(mdd={ev['FULL_30BPS']['mdd_pct']}%,120bps={ev['FULL_120BPS']['mult']}x,ex3={ev['FULL_30BPS']['ex3_mult']}x,ew={ev['FULL_30BPS']['ew_mean_pct']}%,csi_ex={ev['FULL_30BPS']['excess_csi300_pct']}%) | ModeA={ev['FULL_MODE_A']['mult']}x")
    print("S4_Prod_Ref:", {k: (v["mult"], v["n_trades"]) for k, v in prod_ref.items() if isinstance(v, dict)})
    print("Ablation Pos-Only vs Pos+Anti FULL:", ablation["pos_only"]["FULL_30BPS"]["mult"], "vs", ablation["pos_plus_anti"]["FULL_30BPS"]["mult"], "| IS:", ablation["pos_only"]["IS"]["mult"], "vs", ablation["pos_plus_anti"]["IS"]["mult"], "| VAULT:", ablation["pos_only"]["VAULT"]["mult"], "vs", ablation["pos_plus_anti"]["VAULT"]["mult"])
    print("Plateau:", plateau)
    print("Monotonicity IS rho=", mono_is["spearman_r"], "OOS rho=", mono_oos["spearman_r"], "Trunc=", trunc["passed"], "RSS=", br.rss_mb())


if __name__ == "__main__":
    run_10_rounds(precheck=("--precheck" in sys.argv))
