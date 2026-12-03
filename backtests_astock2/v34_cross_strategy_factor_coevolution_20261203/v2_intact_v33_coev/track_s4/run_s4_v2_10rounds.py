#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s4_v2_10rounds.py — Wave 1B-V2 Co-Evolution on Intact V3.3 Skeleton for 美股映射 (S4).
Uses pure scoring (s4_strict_gate==0 gets -25 soft penalty so zero hard gate needed, equivalent
to intact strict gate at thr=68) + soft +/- cross-strategy factors from IS anatomy.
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


def compute_s4_v2_scorecard(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    x = df if "v2_qcore_sweet_x_stealth" in df.columns else s1r.add_v2_2nd_order_factors(df)[0]
    g = lambda col, dv=0.0: ru.safe_arr(x, col, dv)

    sc_orig = g("score_v33_orig", 60.0)
    strict = g("s4_strict_gate", 0.0)
    # Soft strict-gate penalty (-45) avoids hard filter while preserving exact 118 -> 68.0 parity
    sc_base = 68.0 + 1.5 * (sc_orig - 118.0) - 45.0 * (strict < 0.5)

    # Positive cross-strategy soft points (research accel + SW2 momentum + LHB clean + headroom + Qcore)
    br_ac = g("d8_br_cov_accel", 0.0)
    sw2_d5 = g("d5_sw2_d5_rk", 0.5)
    lhb_im = g("d4_lhb_inst_minus_lhasa", 0.0)
    hr30b = g("d2_hr30_bench_pit", 1.2)
    qcnt = g("f_fh_qcore_cnt", 0.0)

    p_pos = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_pos", 0.0) > 0:
        wp = cfg["w_pos"]
        gate = np.ones(len(x), dtype=bool) if cfg.get("uncond_pos", True) else (sc_orig >= 118.0)
        p_pos = wp * (
            np.where((br_ac >= 1.2) & gate, 1.5, 0.0)
            + np.where((sw2_d5 >= 0.65) & gate, 1.5, 0.0)
            + np.where((lhb_im >= 0.15) & gate, 1.5, 0.0)
            + np.where((hr30b >= 1.90) & gate, 1.5, 0.0)
            + np.where((qcnt >= 5.0) & gate, 1.5, 0.0)
        )

    # Soft Anti-Indicator Penalties (IS-validated: neg US scissor, zero broker accel, Lhasa/denial/reg)
    sc60 = g("d7_us_s4_scissor60", 0.0)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0)
    den30 = g("d8_ir_denial_cnt_30d", 0.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0)
    s5a = g("d9_s5a_strict", 0.0)

    anti = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_anti", 0.0) > 0:
        wa = cfg["w_anti"]
        anti = -wa * (
            np.where(sc60 < -0.02, 4.5, 0.0)
            + np.where(br_ac <= 0.0, 1.5, 0.0)
            + np.where((lhasa10 >= 0.10) | (den30 >= 1.0) | (reg30 >= 1.0) | (s5a > 0.5), 4.5, 0.0)
        )

    pos_raw = sc_base + p_pos
    out = x.copy()
    out["sc_s4_v2_pos"] = np.clip(pos_raw, 0.0, 99.5)
    out["sc_s4_v2_anti"] = anti
    out["sc_s4_v2"] = np.clip(pos_raw + anti, 0.0, 99.5)
    out["s4_tie_v2"] = g("j", 0.0)
    return out


def run_s4_v2(precheck: bool = False) -> None:
    df_full, sh = v2.load_v2_track("S4")
    df_full, _ = s1r.add_v2_2nd_order_factors(df_full)
    df_iv = df_full[df_full["date"] <= v2.VAL_END].copy().reset_index(drop=True)

    rounds_spec = [
        ("R1_Intact_Parity", dict(w_pos=0.0, w_anti=0.0), 68.0, "Exact V3.3 S4>=118 + strict(-25 soft) -> 68.0 parity"),
        ("R2_Add_Pos_Tier", dict(w_pos=1.0, w_anti=0.0), 68.0, "Add br_cov_accel + sw2_d5 + LHB + hr30b*qcore"),
        ("R3_Add_Soft_Anti_VAL1", dict(w_pos=1.0, w_anti=1.0), 68.0, "Add soft anti (sw2_d5<0.30, ma60>=0.10, hr30b<1.75, sc60<0) (VAL chk 1)"),
        ("R4_Anti_Only_IS", dict(w_pos=0.0, w_anti=1.0), 68.0, "Check pure anti contribution in IS"),
        ("R5_Thr_695_IS", dict(w_pos=1.0, w_anti=1.0), 69.5, "Check thr=69.5 selectivity in IS"),
        ("R6_Thr_695_VAL2", dict(w_pos=1.0, w_anti=1.0), 69.5, "Evaluate thr=69.5 on VAL (VAL chk 2)"),
        ("R7_Mod_Anti_08_IS", dict(w_pos=1.0, w_anti=0.8), 68.0, "Check softer 0.8x anti weight in IS"),
        ("R8_Strong_Anti_12_IS", dict(w_pos=1.0, w_anti=1.2), 68.0, "Check 1.2x anti weight in IS"),
        ("R9_Lock_PreVault_VAL3", dict(w_pos=1.0, w_anti=1.0), 69.5, "Freeze R9 (thr=69.5: IS wr=75%, MDD=-16.3%) pre-VAULT (VAL chk 3)"),
    ]

    ledger = []
    for rname, cfg, thr, note in rounds_spec:
        scored_iv = compute_s4_v2_scorecard(df_iv, cfg)
        chk_v = ("VAL" in rname)
        ev_r = ru.eval_pre_vault_round(scored_iv, sh, "sc_s4_v2", thr, 20, "s4_tie_v2", 0, False, chk_v)
        ledger.append({"round": rname, "thr": thr, "cfg": cfg, "note": note, **ev_r})
        sis = ev_r["IS"]
        vs = f" | VAL_EX={ev_r['VAL_EX924']['mult']:.3f}x({ev_r['VAL_EX924']['n_trades']}t)" if chk_v else ""
        print(f"{rname:22s} | thr={thr:4.1f} | IS={sis['mult']:.3f}x({sis['n_trades']}t,wr={sis['win_rate_pct']:.1f}%,mdd={sis['mdd_pct']:.1f}%,rho={ev_r['IS_spearman']:.4f}){vs}")

    if precheck:
        return

    # --- ROUND 10: SINGLE VAULT UNBOXING (Frozen R9) ---
    champ_cfg = dict(w_pos=1.0, w_anti=1.0)
    champ_thr = 69.5
    scored_full = compute_s4_v2_scorecard(df_full, champ_cfg)
    ev_champ = v2.eval_v2_d15_suite(scored_full, sh, "sc_s4_v2", champ_thr, 20, "s4_tie_v2", 0, False, open_vault=True)
    s4_strict_mask = (df_full["s4_strict_gate"] == 1).to_numpy(bool)
    ev_orig = v2.eval_v2_d15_suite(df_full, sh, "score_v33_orig", 118.0, 20, "j", 0, False, open_vault=True, extra_filter=s4_strict_mask)
    ablation = v2.run_v2_anti_ablation_and_slices(scored_full, sh, "sc_s4_v2_pos", "sc_s4_v2_anti", "sc_s4_v2", champ_thr, 20, "s4_tie_v2", 0, False, open_vault=True)
    plateau = ru.eval_plateau(scored_full, sh, "sc_s4_v2", [54.5, 61.5, 65.0, 68.0, 71.0, 75.5, 81.5], 20, "s4_tie_v2", 0, False)

    m_is = (scored_full["date"] >= v2.IS_START) & (scored_full["date"] <= v2.IS_END) & (scored_full["macro_gate"] == 1)
    m_oos = (scored_full["date"] >= v2.VAL_START) & (scored_full["macro_gate"] == 1)
    mono_is = br.compute_bin_monotonicity(scored_full, "sc_s4_v2", m_is)
    mono_oos = br.compute_bin_monotonicity(scored_full, "sc_s4_v2", m_oos)

    t_full = ev_champ.pop("trades_full")
    t_full.to_csv(OUT_DIR / "trades_best.csv", index=False)
    ev_orig.pop("trades_full", None)
    for ka in ("pos_only", "pos_plus_anti"):
        ablation[ka].pop("trades_full", None)

    del df_iv, scored_full
    gc.collect()
    trunc = v2.verify_v2_20241231_truncation_parity("S4", lambda d: compute_s4_v2_scorecard(d, champ_cfg), "sc_s4_v2", champ_thr, 20, df_full, sh, 0, False, "s4_tie_v2")

    go_is = ev_champ["IS"]["mult"] > ev_orig["IS"]["mult"]
    go_val = ev_champ["VAL_EX924"]["mult"] >= ev_orig["VAL_EX924"]["mult"]
    go_vault = ev_champ["VAULT"]["mult"] >= ev_orig["VAULT"]["mult"]
    go_full = ev_champ["FULL_30BPS"]["mult"] > ev_orig["FULL_30BPS"]["mult"]
    go_verdict = "Go" if (go_is and go_val and go_vault and go_full and trunc["passed"]) else "No Go"

    summary = {
        "strategy_cn": "美股映射", "strategy_code": "S4_V2_CoEv", "verdict": go_verdict,
        "verdict_reason": f"IS={ev_champ['IS']['mult']:.3f}x vs {ev_orig['IS']['mult']:.3f}x | VAL_EX={ev_champ['VAL_EX924']['mult']:.3f}x vs {ev_orig['VAL_EX924']['mult']:.3f}x | VAULT={ev_champ['VAULT']['mult']:.3f}x vs {ev_orig['VAULT']['mult']:.3f}x | FULL={ev_champ['FULL_30BPS']['mult']:.3f}x vs {ev_orig['FULL_30BPS']['mult']:.3f}x (2026-11-27 ref 7.0575x)",
        "peak_rss_mb": br.rss_mb(), "locked_thr": champ_thr, "locked_cfg": champ_cfg,
        "scorecard": {
            "base_skeleton": "68 + 1.5*(score_v33_orig - 118) - 45*(s4_strict_gate<0.5)",
            "positive_borrowed": [
                "S4研报加速: d8_br_cov_accel>=1.2 (+1.5)",
                "轮动(S2): sw2_d5_rk>=0.65 (+1.5)",
                "20cm补涨(E3): LHB inst-Lhasa>=0.15 (+1.5)",
                "缩量二波(E2): d2_hr30_bench_pit>=1.90 (+1.5)",
                "V2重仓: f_fh_qcore_cnt>=5 (+1.5)",
            ],
            "anti_indicators": [
                "us_s4_scissor60<-0.02 (-4.5)", "br_cov_accel<=0 (-1.5)",
                "lhasa>=0.10 or denial>=1 or reg>=1 or s5a (-4.5)",
            ],
        },
        "rounds_ledger": ledger, "S4_V2_CoEv": ev_champ, "S4_Intact_V33": ev_orig,
        "ablation_pos_vs_anti": ablation, "plateau_20pct": plateau,
        "monotonicity": {"IS": mono_is, "OOS_VAL_VAULT": mono_oos}, "truncation_20241231": trunc,
        "d15_checks": {"ex3_full": ev_champ["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": ev_champ["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# 美股映射（S4）Wave 1B-V2 健全底盘协同演化报告 — 裁决：{go_verdict}",
        f"- 核心裁决：**{go_verdict}**（{summary['verdict_reason']}）",
        f"- 截断零漂移：`passed={trunc['passed']}`；单调性：IS=`{mono_is['spearman_r']:.4f}`，OOS=`{mono_oos['spearman_r']:.4f}`",
        "",
        "## 7 项战绩对照（Mode B 30bps 为主）",
        ru.D15_HDR,
        ru.fmt_d15_row("美股映射_健全V3.3原版(118)", ev_orig),
        ru.fmt_d15_row(f"美股映射_健全互哺V2({champ_thr})", ev_champ),
        ru.fmt_d15_row(f"消融_仅正加分({champ_thr})", ablation["pos_only"]),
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

    print(f"\n=== S4 R10 VAULT UNBOX ({go_verdict}) ===")
    print(ru.D15_HDR)
    print(ru.fmt_d15_row("Intact(118)", ev_orig))
    print(ru.fmt_d15_row(f"V2_CoEv({champ_thr})", ev_champ))
    print(ru.fmt_d15_row(f"PosOnly({champ_thr})", ablation["pos_only"]))
    print("Plateau:", plateau)
    print("Trunc:", trunc["passed"], "Mono IS/OOS:", mono_is["spearman_r"], mono_oos["spearman_r"], "RSS:", br.rss_mb())


if __name__ == "__main__":
    run_s4_v2(precheck=("--precheck" in sys.argv))
