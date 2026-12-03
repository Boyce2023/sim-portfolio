#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s1_10rounds.py — Skeleton-Preserving 10-Round Three-Split Co-Evolution for 政策 (S1).
Preserves S1 two-stage C_sec_lead skeleton (score_zf_base) without clipping saturation,
and layers cross-strategy E2/E3/S3/S4 positive synergies + anti-indicator traps.
"""
from __future__ import annotations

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
from step1_s1_is_anatomy import add_s1_second_order_factors  # noqa: E402

assert "yfinance" not in sys.modules


def compute_s1_scorecard(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    x = df if "d10_s1_dd120_x_hr10_dry" in df.columns else add_s1_second_order_factors(df)[0]
    n = len(x)

    def g(col: str, dv: float = 0.0) -> np.ndarray:
        if col not in x.columns:
            return np.full(n, dv, dtype=np.float64)
        return np.nan_to_num(pd.to_numeric(x[col], errors="coerce").to_numpy(np.float64), nan=dv)

    # 1. Exact S1 two-stage skeleton mapped smoothly onto ~0..88 without top saturation
    sc_base = 0.60 * (g("score_zf_base", 0.0) - 18.0)

    # 2. Borrowed E2 (缩量二波): real float lockup + abnormal vol headroom + 2nd-order interaction
    rt = g("d1_real_turn", 12.0); hr10 = g("d2_hr10_pit", 0.6); hr30b = g("d2_hr30_bench_pit", 1.5)
    d10_dry = g("d10_s1_dd120_x_hr10_dry", 0.0)
    p_e2 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_e2", 0.0) > 0:
        w = cfg["w_e2"]
        p_e2 = w * (
            np.where((rt > 0) & (rt <= 10.5), 3.0, np.where(rt <= 15.0, 1.5, 0.0))
            + np.where((hr10 >= 0.72) & (hr30b >= 1.65), 2.5, np.where(hr10 >= 0.55, 1.0, 0.0))
            + np.where(d10_dry >= 0.020, 2.5, np.where(d10_dry >= 0.010, 1.0, 0.0))
        )

    # 3. Borrowed E3 (20cm补涨): ret_per_turn_x_clv efficiency + institutional mid-large leader slice
    eff = g("d3_ret_per_turn_x_clv", 0.0); fmv = g("d1_fmv_yi", 40.0)
    p_e3 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_e3", 0.0) > 0:
        w = cfg["w_e3"]
        p_e3 = w * (
            np.where(eff >= 0.012, 2.5, np.where(eff >= 0.005, 1.2, 0.0))
            + np.where(fmv >= 45.0, 2.0, np.where(fmv >= 28.0, 0.8, 0.0))
        )

    # 4. Borrowed S3 (主升浪 KPL 20d inst lead) + S4 (美股映射 scissor60)
    kpl_ins = g("d6_kpl_act_inst_aw", -0.5); kpl_20 = g("d6_kpl_in20d_cnt", 0.0); sc60 = g("d7_us_s4_scissor60", 0.0)
    p_s34 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_s34", 0.0) > 0:
        w = cfg["w_s34"]
        p_s34 = w * (
            np.where((kpl_ins >= 0.25) & (kpl_20 >= 1.0), 3.0, np.where(kpl_ins > 0.0, 1.2, 0.0))
            + np.where(sc60 >= 0.15, 2.5, np.where(sc60 >= 0.05, 1.0, 0.0))
        )

    # 5. Anti-Indicator Penalties (反指排雷负扣分)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0); surf = g("d4_lhb_oneday_surf_trap", 0.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0); s5a = g("d9_s5a_strict", 0.0)
    p180 = g("d2_pos180", 0.5); amtr = g("d1_amtr20", 1.0); xq_sg = g("d8_xq_surge_5v60", 0.0)
    anti_raw = np.zeros(n, dtype=np.float64)
    if cfg.get("w_anti", 0.0) > 0:
        wa = cfg["w_anti"]
        anti_raw = -wa * (
            np.where(rt >= 22.0, 14.0, np.where(rt >= 17.5, 6.0, 0.0))
            + np.where(lhasa10 >= 0.15, 10.0, np.where(lhasa10 >= 0.08, 6.0, 0.0))
            + np.where(surf > 0.5, 6.0, 0.0)
            + np.where(reg30 >= 1.0, 6.0, 0.0)
            + np.where(s5a > 0.5, 8.0, 0.0)
            + np.where((hr10 < 0.35) | ((p180 >= 0.72) & (amtr >= 2.5)), 7.0, 0.0)
            + np.where(xq_sg >= 2.5, 5.0, 0.0)
            + np.where(fmv < 22.0, 4.0, 0.0)
        )

    pos_raw = sc_base + p_e2 + p_e3 + p_s34
    out = x.copy()
    out["sc_s1_pos"] = np.clip(pos_raw, 0.0, 99.5)
    out["sc_s1_anti"] = anti_raw
    out["sc_s1_coev"] = np.clip(pos_raw + anti_raw, 0.0, 99.5)
    out["s1_tie_coev"] = 0.5 * g("s1_pol_sc", 0.0) + 0.3 * np.clip(g("d6_kpl_act_inst_aw", 0.0), -1.0, 1.0) + 0.2 * np.clip(eff * 50.0, 0.0, 2.0)
    return out


def run_10_rounds() -> None:
    df_full, sh = br.load_single_track_assets("S1")
    df_full, _ = add_s1_second_order_factors(df_full)
    df_iv = df_full[df_full["date"] <= br.VAL_END].copy().reset_index(drop=True)  # ZERO VAULT!

    rounds_spec = [
        ("R1_Skeleton_0_100", dict(w_e2=0.0, w_e3=0.0, w_s34=0.0, w_anti=0.0), 58.2, "Exact S1 ZF skeleton mapped 0-100 (equiv to thr=115)"),
        ("R2_Add_E2_LockRoom", dict(w_e2=1.0, w_e3=0.0, w_s34=0.0, w_anti=0.0), 62.0, "Inject E2 real_turn<=10.5/15 + hr10/hr30_bench + dd120*hr10_dry"),
        ("R3_Add_E3_Micro_VAL1", dict(w_e2=1.0, w_e3=1.0, w_s34=0.0, w_anti=0.0), 65.0, "Inject E3 turnover_eff*CLV + mid-large leader fmv>=45 (VAL checkpoint 1)"),
        ("R4_Add_S3_KPL_S4_US", dict(w_e2=1.0, w_e3=1.0, w_s34=1.0, w_anti=0.0), 66.0, "Inject S3 KPL 20d inst lead + S4 US 60d scissor"),
        ("R5_Add_Anti_Traps", dict(w_e2=1.0, w_e3=1.0, w_s34=1.0, w_anti=1.0), 65.0, "Activate anti-indicator penalties (real_turn>=17.5/22, Lhasa, reg, S5a, redline)"),
        ("R6_Cliff_Check_VAL2", dict(w_e2=1.0, w_e3=1.0, w_s34=1.0, w_anti=1.0), 67.0, "Check tighter boundary thr=67 vs 65 on IS & VAL (VAL checkpoint 2)"),
        ("R7_Fine_Tune_E2_Anti", dict(w_e2=1.1, w_e3=0.9, w_s34=0.9, w_anti=1.0), 66.0, "Fine-tune weights in IS favoring E2 chip lock & headroom"),
        ("R8_Tighten_Thr_68", dict(w_e2=1.1, w_e3=0.9, w_s34=0.9, w_anti=1.0), 68.0, "Test tighter 68 threshold in IS plateau"),
        ("R9_Lock_PreVault_VAL3", dict(w_e2=1.1, w_e3=0.9, w_s34=0.9, w_anti=1.0), 65.0, "Lock champion S1_CoEv scorecard (thr=65) pre-VAULT (VAL checkpoint 3)"),
    ]

    ledger = []
    for rname, cfg, thr, note in rounds_spec:
        scored = compute_s1_scorecard(df_iv, cfg)
        check_val = ("VAL" in rname)
        _, s_is = br.simulate_single_slot(scored, sh, "sc_s1_coev", thr, 40, 30.0, "B", "s1_tie_coev", True, 8, True, br.IS_START, br.IS_END, br.IS_END)
        m_is = (scored["date"] >= br.IS_START) & (scored["date"] <= br.IS_END) & (scored["macro_gate"] == 1)
        mono_is = br.compute_bin_monotonicity(scored, "sc_s1_coev", m_is)
        rec = {"round": rname, "thr": thr, "note": note, "IS": s_is, "IS_spearman": mono_is["spearman_r"], "IS_bins": mono_is["bins"]}
        if check_val:
            _, s_vr = br.simulate_single_slot(scored, sh, "sc_s1_coev", thr, 40, 30.0, "B", "s1_tie_coev", True, 8, True, br.VAL_START, br.VAL_END, br.VAL_END, False)
            _, s_vx = br.simulate_single_slot(scored, sh, "sc_s1_coev", thr, 40, 30.0, "B", "s1_tie_coev", True, 8, True, br.VAL_START, br.VAL_END, br.VAL_END, True)
            rec["VAL_RAW"] = s_vr; rec["VAL_EX924"] = s_vx
        ledger.append(rec)
        vstr = f" | VAL_EX924={rec['VAL_EX924']['mult']}x({rec['VAL_EX924']['n_trades']}t)" if check_val else ""
        print(f"{rname}: IS={s_is['mult']}x({s_is['n_trades']}t,wr={s_is['win_rate_pct']}%,mdd={s_is['mdd_pct']}%,rho={mono_is['spearman_r']}){vstr}")

    champ_cfg = dict(w_e2=1.1, w_e3=0.9, w_s34=0.9, w_anti=1.0)
    champ_thr = 65.0

    # --- ROUND 10: SINGLE VAULT UNBOXING + FULL AUDIT ---
    scored_full = compute_s1_scorecard(df_full, champ_cfg)
    ev_champ = br.eval_full_d15_suite(scored_full, sh, "sc_s1_coev", champ_thr, 40, "s1_tie_coev", 8, True, open_vault=True)
    ev_zf115 = br.eval_full_d15_suite(scored_full, sh, "score_zf_base", 115.0, 40, "s1_pol_sc", 8, True, open_vault=True)
    ev_zf120 = br.eval_full_d15_suite(scored_full, sh, "score_zf_base", 120.0, 40, "s1_pol_sc", 8, True, open_vault=True)
    ablation = br.run_anti_ablation_and_slices(scored_full, sh, "sc_s1_pos", "sc_s1_anti", "sc_s1_coev", champ_thr, 40, "s1_tie_coev", 8, True, open_vault=True)

    plateau = {}
    for pt in (54.0, 58.0, 62.0, 65.0, 68.0, 72.0, 76.0):
        ep = br.eval_full_d15_suite(scored_full, sh, "sc_s1_coev", pt, 40, "s1_tie_coev", 8, True, open_vault=True)
        plateau[str(int(pt))] = {
            "IS_mult": ep["IS"]["mult"], "IS_n": ep["IS"]["n_trades"],
            "VAL_EX924_mult": ep["VAL_EX924"]["mult"], "VAL_EX924_n": ep["VAL_EX924"]["n_trades"],
            "VAULT_mult": ep["VAULT"]["mult"], "VAULT_n": ep["VAULT"]["n_trades"],
            "FULL_mult": ep["FULL_30BPS"]["mult"], "FULL_mdd": ep["FULL_30BPS"]["mdd_pct"],
        }

    m_is = (scored_full["date"] >= br.IS_START) & (scored_full["date"] <= br.IS_END) & (scored_full["macro_gate"] == 1)
    m_oos = (scored_full["date"] >= br.VAL_START) & (scored_full["macro_gate"] == 1)
    mono_is = br.compute_bin_monotonicity(scored_full, "sc_s1_coev", m_is)
    mono_oos = br.compute_bin_monotonicity(scored_full, "sc_s1_coev", m_oos)
    trunc = br.verify_20241231_truncation_parity("S1", lambda d: compute_s1_scorecard(d, champ_cfg), "sc_s1_coev", champ_thr, 40, df_full, sh, 8, True, "s1_tie_coev")
    xc = scored_full[(scored_full["date"] == "2026-04-08") & (scored_full["code"] == "300139")][["date", "code", "score_zf_base", "sc_s1_pos", "sc_s1_anti", "sc_s1_coev", "d1_real_turn"]].to_dict("records")
    prod_ref = br.load_v33_prod_reference(sh).get("S1_Prod", {})

    t_full = ev_champ.pop("trades_full")
    t_full.to_csv(OUT_DIR / "trades_best.csv", index=False)
    for ev_d in (ev_zf115, ev_zf120): ev_d.pop("trades_full", None)
    for k_ab in ("pos_only", "pos_plus_anti"): ablation[k_ab].pop("trades_full", None)

    summary = {
        "strategy_cn": "政策", "strategy_code": "S1_CoEv", "peak_rss_mb": br.rss_mb(), "locked_thr": champ_thr,
        "scorecard": {
            "base_skeleton": "0.60*(score_zf_base - 18)",
            "positive_borrowed": [
                "缩量二波(E2): d1_real_turn<=10.5/15 (+3.3/+1.65), d2_hr10_pit>=0.72 & hr30_bench>=1.65 (+2.75/+1.1), d10_s1_dd120_x_hr10_dry (+2.75/+1.1)",
                "20cm补涨(E3): d3_ret_per_turn_x_clv>=0.012/0.005 (+2.25/+1.08), d1_fmv_yi>=45/28 (+1.8/+0.72)",
                "主升浪(S3)+美股映射(S4): d6_kpl_act_inst_aw>=0.25&kpl20 (+2.7), d7_us_s4_scissor60>=0.15/0.05 (+2.25/+0.9)",
            ],
            "anti_indicators": ["d1_real_turn>=22/17.5 (-14/-6)", "d4_lhb_lhasa_max_10d>=0.15/0.08 (-10/-6)", "d4_lhb_oneday_surf_trap (-6)", "d8_reg_notice_30d_cnt>=1 (-6)", "d9_s5a_strict (-8)", "hr10<0.35 or climax (-7)", "xq_surge>=2.5 (-5)", "fmv<22 (-4)"],
        },
        "rounds_ledger": ledger, "S1_CoEv": ev_champ, "S1_ZF_Base_115": ev_zf115, "S1_ZF_Base_120": ev_zf120,
        "S1_Prod_Ref": prod_ref, "ablation_pos_vs_anti": ablation, "plateau_20pct": plateau,
        "monotonicity": {"IS": mono_is, "OOS_VAL_VAULT": mono_oos}, "truncation_20241231": trunc, "case_300139_20260408": xc,
        "d15_checks": {"ex3_full": ev_champ["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": ev_champ["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ROUND 10 VAULT UNBOXING SUMMARY (政策 S1_CoEv vs Baselines) ===")
    for lbl, ev in [("S1_CoEv(65)", ev_champ), ("S1_ZF_Base(115)", ev_zf115), ("S1_ZF_Base(120)", ev_zf120)]:
        print(f"{lbl:16s} | IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%) | VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t) | VAULT={ev['VAULT']['mult']}x({ev['VAULT']['n_trades']}t) | FULL={ev['FULL_30BPS']['mult']}x(mdd={ev['FULL_30BPS']['mdd_pct']}%,120bps={ev['FULL_120BPS']['mult']}x,ex3={ev['FULL_30BPS']['ex3_mult']}x,csi_ex={ev['FULL_30BPS']['excess_csi300_pct']}%) | ModeA={ev['FULL_MODE_A']['mult']}x")
    print("S1_Prod_Ref:", {k: (v["mult"], v["n_trades"]) for k, v in prod_ref.items() if isinstance(v, dict)})
    print("Ablation Pos-Only vs Pos+Anti FULL:", ablation["pos_only"]["FULL_30BPS"]["mult"], "vs", ablation["pos_plus_anti"]["FULL_30BPS"]["mult"], "VAULT:", ablation["pos_only"]["VAULT"]["mult"], "vs", ablation["pos_plus_anti"]["VAULT"]["mult"])
    print("Plateau:", plateau)
    print("300139 2026-04-08:", xc)
    print("Monotonicity IS rho=", mono_is["spearman_r"], "OOS rho=", mono_oos["spearman_r"], "Trunc=", trunc["passed"], "RSS=", br.rss_mb())
    print("FULL TRADES S1_CoEv:\n", t_full.to_string(index=False))


if __name__ == "__main__":
    run_10_rounds()
