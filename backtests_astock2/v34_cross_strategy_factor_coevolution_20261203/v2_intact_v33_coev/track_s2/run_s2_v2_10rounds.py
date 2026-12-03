#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s2_v2_10rounds.py — Wave 1B-V2 Co-Evolution on Intact V3.3 Qcore Skeleton for 轮动 (S2).
Preserves Q1/Q3 core-Top10, two-stage SW2 leader rank, and discrete score tiers so s2_tie_orig
continues breaking within-tier ties while soft +/- cross-strategy points elevate PM new-face dry
breakouts and demote Lhasa/high-turn/climax traps (zero hard cuts).
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
V2_DIR = OUT_DIR.parent
ROOT_V34 = V2_DIR.parent
for p in (str(ROOT_V34), str(V2_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import v3_coev_factor_bridge as br  # noqa: E402
import v2_intact_bridge as v2  # noqa: E402
import step1_is_anatomy_runner as s1r  # noqa: E402
import v2_report_utils as ru  # noqa: E402

assert "yfinance" not in sys.modules


def compute_s2_v2_scorecard(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    x = df if "v2_qcore_sweet_x_stealth" in df.columns else s1r.add_v2_2nd_order_factors(df)[0]
    g = lambda col, dv=0.0: ru.safe_arr(x, col, dv)

    # 1. Intact V3.3 Qcore discrete tiers: 1.5 pt per orig point, 91 -> 68.0 exact parity
    qc = g("score_v33_qcore", 76.0)
    sc_base = 68.0 + 1.5 * (qc - 91.0)

    # 2. Positive cross-strategy tier boosts (+1.5 discrete multiples preserving s2_tie_orig within tier;
    # interaction-gated on qc>=91 so cross-strategy resonance re-ranks qualifying leaders without loosening 91 bar)
    pmnf = g("v2_pm_nf_x_hr10_dry", 0.0)
    wake = g("d10_coev_s2_stealth_wake", 0.0)
    hr10m = g("d2_hr10_min10", 0.4)
    lhb_im = g("d4_lhb_inst_minus_lhasa", 0.0)
    p_pos = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_pmnf", 0.0) > 0:
        p_pos = p_pos + cfg["w_pmnf"] * np.where((pmnf >= 0.50) & (qc >= 91.0), 1.5, 0.0)
    if cfg.get("w_e3", 0.0) > 0:
        p_pos = p_pos + cfg["w_e3"] * np.where((lhb_im >= 0.15) & (qc >= 91.0), 1.5, 0.0)
    if cfg.get("w_e2s1", 0.0) > 0:
        p_pos = p_pos + cfg["w_e2s1"] * np.where((wake >= 0.65) & (hr10m >= 0.65) & (qc >= 91.0), 1.5, 0.0)

    # 3. Soft Anti-Indicator Penalties (-3.0 / -4.5 stepped demotions — zero hard cuts; no blind rt/hr10 kill)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0)
    exh = g("d10_coev_anti_climax_exh", 0.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0)
    s5a = g("d9_s5a_strict", 0.0)
    anti = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_anti", 0.0) > 0:
        anti = -cfg["w_anti"] * (
            np.where(lhb_im < -0.10, 4.5, 0.0)
            + np.where(lhasa10 >= 0.15, 3.0, 0.0)
            + np.where(exh >= 1.0, 3.0, 0.0)
            + np.where((reg30 >= 1.0) | (s5a > 0.5), 4.5, 0.0)
        )

    pos_raw = sc_base + p_pos
    out = x.copy()
    out["sc_s2_v2_pos"] = np.clip(pos_raw, 0.0, 99.5)
    out["sc_s2_v2_anti"] = anti
    out["sc_s2_v2"] = np.clip(pos_raw + anti, 0.0, 99.5)
    out["s2_tie_v2"] = g("s2_tie_orig", 0.0)
    return out


def run_s2_v2(precheck: bool = False) -> None:
    df_full, sh = v2.load_v2_track("S2")
    df_full, _ = s1r.add_v2_2nd_order_factors(df_full)
    df_iv = df_full[df_full["date"] <= v2.VAL_END].copy().reset_index(drop=True)

    rounds_spec = [
        ("R1_Intact_Qcore_Parity", dict(w_pmnf=0.0, w_e3=0.0, w_e2s1=0.0, w_anti=0.0), 68.0, "Exact Qcore>=91 -> 68.0 & s2_tie_orig parity"),
        ("R2_Add_PMNF_Dry", dict(w_pmnf=1.0, w_e3=0.0, w_e2s1=0.0, w_anti=0.0), 68.0, "Add V2 Top50 PM new face * hr10_dry tier lift"),
        ("R3_Add_E3_LHB_VAL1", dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=0.0, w_anti=0.0), 68.0, "Add E3 clean LHB inst-Lhasa>=0.15 tier lift (VAL chk 1)"),
        ("R4_Add_E2_Stealth_Dry", dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=1.0, w_anti=0.0), 68.0, "Add E2 stealth_wake>=0.65 & hr10_min10>=0.65 tier lift"),
        ("R5_Add_Soft_Anti_Core", dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=1.0, w_anti=1.0), 68.0, "Activate soft anti (-4.5 LHBneg, -3 Lhasa, -3 climax, -4.5 reg/s5a)"),
        ("R6_Check_Plateau_VAL2", dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=1.0, w_anti=1.0), 69.5, "Check thr=69.5 plateau invariance (VAL chk 2)"),
        ("R7_Anti_Scale_08_IS", dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=1.0, w_anti=0.8), 68.0, "Test softer 0.8x anti weight in IS"),
        ("R8_Thr_665_IS", dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=1.0, w_anti=1.0), 66.5, "Test relaxed thr=66.5 in IS"),
        ("R9_Lock_PreVault_VAL3", dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=1.0, w_anti=1.0), 68.0, "Freeze R9 champion (thr=68.0) pre-VAULT (VAL chk 3)"),
    ]

    ledger = []
    for rname, cfg, thr, note in rounds_spec:
        scored_iv = compute_s2_v2_scorecard(df_iv, cfg)
        chk_v = ("VAL" in rname)
        ev_r = ru.eval_pre_vault_round(scored_iv, sh, "sc_s2_v2", thr, 10, "s2_tie_v2", 0, False, chk_v, prefilter_buyable_before_top3=True)
        ledger.append({"round": rname, "thr": thr, "cfg": cfg, "note": note, **ev_r})
        sis = ev_r["IS"]
        vs = f" | VAL_EX={ev_r['VAL_EX924']['mult']:.3f}x({ev_r['VAL_EX924']['n_trades']}t)" if chk_v else ""
        print(f"{rname:24s} | thr={thr:4.1f} | IS={sis['mult']:.3f}x({sis['n_trades']}t,wr={sis['win_rate_pct']:.1f}%,mdd={sis['mdd_pct']:.1f}%,rho={ev_r['IS_spearman']:.4f}){vs}")

    if precheck:
        return

    # --- ROUND 10: SINGLE VAULT UNBOXING (ZERO RETUNING AFTER!) ---
    champ_cfg = dict(w_pmnf=1.0, w_e3=1.0, w_e2s1=1.0, w_anti=1.0)
    champ_thr = 68.0
    scored_full = compute_s2_v2_scorecard(df_full, champ_cfg)
    ev_champ = v2.eval_v2_d15_suite(scored_full, sh, "sc_s2_v2", champ_thr, 10, "s2_tie_v2", 0, False, open_vault=True, prefilter_buyable_before_top3=True)
    ev_orig = v2.eval_v2_d15_suite(scored_full, sh, "score_v33_qcore", 91.0, 10, "s2_tie_orig", 0, False, open_vault=True, prefilter_buyable_before_top3=True)
    ev_perstock = v2.eval_v2_d15_suite(scored_full, sh, "score_v33_orig", 91.0, 10, "s2_tie_orig", 0, False, open_vault=True, prefilter_buyable_before_top3=True)
    ablation = v2.run_v2_anti_ablation_and_slices(scored_full, sh, "sc_s2_v2_pos", "sc_s2_v2_anti", "sc_s2_v2", champ_thr, 10, "s2_tie_v2", 0, False, open_vault=True, prefilter_buyable_before_top3=True)
    plateau = ru.eval_plateau(scored_full, sh, "sc_s2_v2", [54.5, 61.5, 65.0, 68.0, 71.0, 75.5, 81.5], 10, "s2_tie_v2", 0, False, prefilter_buyable_before_top3=True)

    m_is = (scored_full["date"] >= v2.IS_START) & (scored_full["date"] <= v2.IS_END) & (scored_full["macro_gate"] == 1)
    m_oos = (scored_full["date"] >= v2.VAL_START) & (scored_full["macro_gate"] == 1)
    mono_is = br.compute_bin_monotonicity(scored_full, "sc_s2_v2", m_is)
    mono_oos = br.compute_bin_monotonicity(scored_full, "sc_s2_v2", m_oos)

    t_full = ev_champ.pop("trades_full")
    t_full.to_csv(OUT_DIR / "trades_best.csv", index=False)
    for ev_d in (ev_orig, ev_perstock):
        ev_d.pop("trades_full", None)
    for ka in ("pos_only", "pos_plus_anti"):
        ablation[ka].pop("trades_full", None)

    need_cols = [c for c in ["date", "ti", "j", "j_sub", "ticker", "code", "sw2", "macro_gate", "score_v33_orig", "score_v33_qcore", "s2_tie_orig", "fwd_buyable", "fwd_ret", "v2_qcore_sweet_x_stealth", "v2_pm_nf_x_hr10_dry", "d10_coev_s2_stealth_wake", "d2_hr10_min10", "d4_lhb_inst_minus_lhasa", "d4_lhb_lhasa_max_10d", "d10_coev_anti_climax_exh", "d8_reg_notice_30d_cnt", "d9_s5a_strict", "d2_hr10_pit", "f_pm_newface_anti_old", "f_fh_qcore_sq", "d1_real_turn"] if c in df_full.columns]
    df_slim = df_full[need_cols].copy()
    del df_iv, scored_full, df_full
    gc.collect()
    trunc = v2.verify_v2_20241231_truncation_parity("S2", lambda d: compute_s2_v2_scorecard(d, champ_cfg), "sc_s2_v2", champ_thr, 10, df_slim, sh, 0, False, "s2_tie_v2", prefilter_buyable_before_top3=True)
    del df_slim; gc.collect()

    go_is = ev_champ["IS"]["mult"] > ev_orig["IS"]["mult"]
    go_val = ev_champ["VAL_EX924"]["mult"] >= ev_orig["VAL_EX924"]["mult"] * 0.90
    go_vault = ev_champ["VAULT"]["mult"] >= ev_orig["VAULT"]["mult"] * 0.90
    go_full = ev_champ["FULL_30BPS"]["mult"] > ev_orig["FULL_30BPS"]["mult"]
    go_verdict = "Go" if (go_is and go_val and go_vault and go_full and trunc["passed"]) else "No Go"

    summary = {
        "strategy_cn": "轮动", "strategy_code": "S2_V2_CoEv", "verdict": go_verdict,
        "verdict_reason": f"IS={ev_champ['IS']['mult']:.3f}x vs {ev_orig['IS']['mult']:.3f}x | VAL_EX={ev_champ['VAL_EX924']['mult']:.3f}x vs {ev_orig['VAL_EX924']['mult']:.3f}x | VAULT={ev_champ['VAULT']['mult']:.3f}x vs {ev_orig['VAULT']['mult']:.3f}x | FULL={ev_champ['FULL_30BPS']['mult']:.3f}x vs {ev_orig['FULL_30BPS']['mult']:.3f}x",
        "peak_rss_mb": br.rss_mb(), "locked_thr": champ_thr, "locked_cfg": champ_cfg,
        "scorecard": {
            "base_skeleton": "68 + 1.5*(score_v33_qcore - 91) (保留Q1/Q3核心重仓、Top50新面孔反抱团与SW2两段领先+s2_tie_orig层内排序)",
            "positive_borrowed": [
                "V2跨策略(Top50×缩量): v2_pm_nf_x_hr10_dry>=0.50 & qc>=91 (+1.5)",
                "20cm补涨(E3): d4_lhb_inst_minus_lhasa>=0.15 & qc>=91 (+1.5)",
                "缩量二波(E2): stealth_wake>=0.65 & hr10_min10>=0.65 & qc>=91 (+1.5)",
            ],
            "anti_indicators": [
                "LHB inst-Lhasa<-0.10 (-4.5)", "lhb_lhasa_max_10d>=0.15 (-3.0)",
                "climax_exh>=1 (-3.0)", "reg_notice>=1 or s5a (-4.5)",
            ],
        },
        "rounds_ledger": ledger, "S2_V2_CoEv": ev_champ, "S2_Intact_Qcore": ev_orig, "S2_LiveBug_PerStock": ev_perstock,
        "ablation_pos_vs_anti": ablation, "plateau_20pct": plateau,
        "monotonicity": {"IS": mono_is, "OOS_VAL_VAULT": mono_oos}, "truncation_20241231": trunc,
        "d15_checks": {"ex3_full": ev_champ["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": ev_champ["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# 轮动（S2）Wave 1B-V2 健全底盘协同演化报告 — 裁决：{go_verdict}",
        f"- 核心裁决：**{go_verdict}**（{summary['verdict_reason']}）",
        f"- 截断零漂移：`passed={trunc['passed']}`；单调性：IS=`{mono_is['spearman_r']:.4f}`，OOS=`{mono_oos['spearman_r']:.4f}`",
        "",
        "## 7 项战绩对照（Mode B 30bps 为主）",
        ru.D15_HDR,
        ru.fmt_d15_row("轮动_健全Qcore原版(91)", ev_orig),
        ru.fmt_d15_row(f"轮动_健全互哺V2({champ_thr})", ev_champ),
        ru.fmt_d15_row(f"消融_仅正加分({champ_thr})", ablation["pos_only"]),
        ru.fmt_d15_row("参考_V33实盘续尾bug版", ev_perstock),
        "",
        "## R1-R9 三段演化台账（VAULT 严格物理封仓）",
        "| Round | Thr | IS Mult (n, WR, MDD) | IS Rho | VAL(ex924) | Note |",
        "|---|---|---|---|---|---|",
    ]
    for rec in ledger:
        s = rec["IS"]
        vx = f"{rec['VAL_EX924']['mult']:.3f}x({rec['VAL_EX924']['n_trades']}t)" if "VAL_EX924" in rec else "locked"
        md.append(f"| {rec['round']} | {rec['thr']} | {s['mult']:.3f}x ({s['n_trades']}t, {s['win_rate_pct']:.1f}%, {s['mdd_pct']:.1f}%) | {rec['IS_spearman']:.4f} | {vx} | {rec['note']} |")
    (OUT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\n=== S2 R10 VAULT UNBOX ({go_verdict}) ===")
    print(ru.D15_HDR)
    print(ru.fmt_d15_row("Intact_Qcore(91)", ev_orig))
    print(ru.fmt_d15_row(f"V2_CoEv({champ_thr})", ev_champ))
    print(ru.fmt_d15_row(f"PosOnly({champ_thr})", ablation["pos_only"]))
    print("Plateau:", plateau)
    print("Trunc:", trunc["passed"], "Mono IS/OOS:", mono_is["spearman_r"], mono_oos["spearman_r"], "RSS:", br.rss_mb())


if __name__ == "__main__":
    run_s2_v2(precheck=("--precheck" in sys.argv))
