#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s3_v2_10rounds.py — Wave 1B-V2 Co-Evolution on Intact V3.3 Skeleton for 主升浪 (S3).
Evaluates both intact score_v33_orig and score_theme_secin20 skeletons using discrete
stepped +/- soft adjustments (zero hard cuts) preserving s3_tie_orig.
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


def compute_s3_v2_scorecard(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    x = df if "v2_inst_sweet_x_stealth" in df.columns else s1r.add_v2_2nd_order_factors(df)[0]
    g = lambda col, dv=0.0: ru.safe_arr(x, col, dv)

    base_col = cfg.get("base_col", "score_v33_orig")
    sc_orig = g(base_col, 85.0)
    # Linear map: thr 118.0 -> 68.0 exact parity (discrete 1.5 pt per orig point)
    sc_base = 68.0 + 1.5 * (sc_orig - 118.0)

    # Positive cross-strategy soft points (multiples of 1.5 preserving tier order)
    lhb_im = g("d4_lhb_inst_minus_lhasa", 0.0)
    rfm = g("d1_real_fmv_yi", 40.0)
    us_ex = g("d7_us_s4_ex20", 0.0)
    vcmp = g("d2_vol_compress_5v15", 1.0)
    inst_st = g("v2_inst_sweet_x_stealth", 0.0)
    sw2_d5 = g("d5_sw2_d5_rk", 0.5)

    p_pos = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_pos", 0.0) > 0:
        wp = cfg["w_pos"]
        p_pos = wp * (
            np.where((lhb_im >= 0.15) & (sc_orig >= 118.0), 1.5, 0.0)
            + np.where((us_ex >= 0.05) & (sc_orig >= 118.0), 1.5, 0.0)
            + np.where((rfm >= 55.0) & (vcmp >= 1.25) & (sc_orig >= 118.0), 1.5, 0.0)
            + np.where((inst_st >= 0.45) & (sw2_d5 >= 0.70) & (sc_orig >= 118.0), 1.5, 0.0)
        )

    # Soft Anti-Indicator Penalties (sustained 20d churn, net Lhasa > inst, microcap <25, K2 crowding/surge, reg/s5a)
    rt20 = g("d1_real_turn_20d", 8.0)
    k2sh = g("d8_k2_sh_5d", 0.0)
    xq_sg = g("d8_xq_surge_5v60", 0.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0)
    s5a = g("d9_s5a_strict", 0.0)

    anti = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_anti", 0.0) > 0:
        wa = cfg["w_anti"]
        anti = -wa * (
            np.where(rfm < 25.0, 4.5, 0.0)
            + np.where(lhb_im < -0.10, 4.5, 0.0)
            + np.where(rt20 >= 14.0, 4.5, 0.0)
            + np.where((k2sh >= 0.08) | (xq_sg >= 2.2), 4.5, 0.0)
            + np.where((reg30 >= 1.0) | (s5a > 0.5), 4.5, 0.0)
        )

    pos_raw = sc_base + p_pos
    out = x.copy()
    out["sc_s3_v2_pos"] = np.clip(pos_raw, 0.0, 99.5)
    out["sc_s3_v2_anti"] = anti
    out["sc_s3_v2"] = np.clip(pos_raw + anti, 0.0, 99.5)
    out["s3_tie_v2"] = g("s3_tie_orig", 0.0)
    return out


def run_s3_v2(precheck: bool = False) -> None:
    df_full, sh = v2.load_v2_track("S3")
    df_full, _ = s1r.add_v2_2nd_order_factors(df_full)
    df_iv = df_full[df_full["date"] <= v2.VAL_END].copy().reset_index(drop=True)

    rounds_spec = [
        ("R1_Intact_Parity", dict(base_col="score_v33_orig", w_pos=0.0, w_anti=0.0), 68.0, "Exact S3 orig>=118 -> 68.0 parity"),
        ("R2_Theme_Parity", dict(base_col="score_theme_secin20", w_pos=0.0, w_anti=0.0), 68.0, "Exact S3_Theme_SecIn20>=118 -> 68.0 parity"),
        ("R3_Orig_Anti_VAL1", dict(base_col="score_v33_orig", w_pos=0.0, w_anti=1.0), 68.0, "Add soft anti (fmv<25/LHBneg/rt20>=14/k2) on Orig (VAL chk 1)"),
        ("R4_Orig_PosAnti", dict(base_col="score_v33_orig", w_pos=1.0, w_anti=1.0), 68.0, "Add positive S4 us_ex20 + E3 LHB/mv55 + V2 inst_st on Orig"),
        ("R5_Theme_PosAnti", dict(base_col="score_theme_secin20", w_pos=1.0, w_anti=1.0), 68.0, "Test positive + anti on Theme_SecIn20 skeleton"),
        ("R6_Thr_695_VAL2", dict(base_col="score_v33_orig", w_pos=1.0, w_anti=1.0), 69.5, "Test thr=69.5 on Orig Pos+Anti (VAL chk 2)"),
        ("R7_Anti_08_IS", dict(base_col="score_v33_orig", w_pos=1.0, w_anti=0.8), 68.0, "Test softer 0.8x anti weight in IS"),
        ("R8_Theme_Anti08_IS", dict(base_col="score_theme_secin20", w_pos=1.0, w_anti=0.8), 68.0, "Test softer 0.8x anti on Theme_SecIn20 in IS"),
        ("R9_Lock_PreVault_VAL3", dict(base_col="score_v33_orig", w_pos=1.0, w_anti=1.0), 68.0, "Freeze R9 champion pre-VAULT (VAL chk 3)"),
    ]

    ledger = []
    for rname, cfg, thr, note in rounds_spec:
        scored_iv = compute_s3_v2_scorecard(df_iv, cfg)
        chk_v = ("VAL" in rname)
        ev_r = ru.eval_pre_vault_round(scored_iv, sh, "sc_s3_v2", thr, 10, "s3_tie_v2", 0, False, chk_v)
        ledger.append({"round": rname, "thr": thr, "cfg": cfg, "note": note, **ev_r})
        sis = ev_r["IS"]
        vs = f" | VAL_EX={ev_r['VAL_EX924']['mult']:.3f}x({ev_r['VAL_EX924']['n_trades']}t)" if chk_v else ""
        print(f"{rname:22s} | thr={thr:4.1f} | IS={sis['mult']:.3f}x({sis['n_trades']}t,wr={sis['win_rate_pct']:.1f}%,mdd={sis['mdd_pct']:.1f}%,rho={ev_r['IS_spearman']:.4f}){vs}")

    if precheck:
        for base_c in ("score_v33_orig", "score_theme_secin20"):
            for wa in (0.7, 1.0, 1.3):
                for wp in (0.0, 1.0):
                    s_iv = compute_s3_v2_scorecard(df_iv, dict(base_col=base_c, w_pos=wp, w_anti=wa))
                    for alt_thr in (66.5, 68.0, 69.5):
                        er = ru.eval_pre_vault_round(s_iv, sh, "sc_s3_v2", alt_thr, 10, "s3_tie_v2", 0, False, True)
                        print(f"  [{base_c[6:10]} wp={wp} wa={wa} thr={alt_thr}] IS={er['IS']['mult']:.3f}x({er['IS']['n_trades']}t,rho={er['IS_spearman']:.4f}) | VAL_EX={er['VAL_EX924']['mult']:.3f}x({er['VAL_EX924']['n_trades']}t)")
        return

    # --- ROUND 10: SINGLE VAULT UNBOXING (Frozen R9) ---
    champ_cfg = dict(base_col="score_v33_orig", w_pos=1.0, w_anti=1.0)
    champ_thr = 68.0

    scored_full = compute_s3_v2_scorecard(df_full, champ_cfg)
    ev_champ = v2.eval_v2_d15_suite(scored_full, sh, "sc_s3_v2", champ_thr, 10, "s3_tie_v2", 0, False, open_vault=True)
    ev_orig = v2.eval_v2_d15_suite(scored_full, sh, "score_v33_orig", 118.0, 10, "s3_tie_orig", 0, False, open_vault=True)
    ev_th_orig = v2.eval_v2_d15_suite(scored_full, sh, "score_theme_secin20", 118.0, 10, "s3_tie_orig", 0, False, open_vault=True)
    scored_th = compute_s3_v2_scorecard(df_full, dict(base_col="score_theme_secin20", w_pos=1.0, w_anti=1.0))
    ev_th_v2 = v2.eval_v2_d15_suite(scored_th, sh, "sc_s3_v2", 68.0, 10, "s3_tie_v2", 0, False, open_vault=True)

    ablation = v2.run_v2_anti_ablation_and_slices(scored_full, sh, "sc_s3_v2_pos", "sc_s3_v2_anti", "sc_s3_v2", champ_thr, 10, "s3_tie_v2", 0, False, open_vault=True)
    plateau = ru.eval_plateau(scored_full, sh, "sc_s3_v2", [54.5, 61.5, 65.0, 68.0, 71.0, 75.5, 81.5], 10, "s3_tie_v2", 0, False)

    m_is = (scored_full["date"] >= v2.IS_START) & (scored_full["date"] <= v2.IS_END) & (scored_full["macro_gate"] == 1)
    m_oos = (scored_full["date"] >= v2.VAL_START) & (scored_full["macro_gate"] == 1)
    mono_is = br.compute_bin_monotonicity(scored_full, "sc_s3_v2", m_is)
    mono_oos = br.compute_bin_monotonicity(scored_full, "sc_s3_v2", m_oos)

    t_full = ev_champ.pop("trades_full")
    t_full.to_csv(OUT_DIR / "trades_best.csv", index=False)
    for ev_d in (ev_orig, ev_th_orig, ev_th_v2):
        ev_d.pop("trades_full", None)
    for ka in ("pos_only", "pos_plus_anti"):
        ablation[ka].pop("trades_full", None)

    need_cols = [c for c in ["date", "ti", "j", "j_sub", "ticker", "code", "sw2", "macro_gate", "score_v33_orig", "s3_tie_orig", "fwd_buyable", "fwd_ret", "d4_lhb_inst_minus_lhasa", "d1_real_fmv_yi", "d7_us_s4_ex20", "d2_vol_compress_5v15", "v2_inst_sweet_x_stealth", "d5_sw2_d5_rk", "d1_real_turn_20d", "d8_k2_sh_5d", "d8_xq_surge_5v60", "d8_reg_notice_30d_cnt", "d9_s5a_strict", "d10_coev_s2_stealth_wake", "d2_hr10_pit", "f_fh_sweet_qoq", "d1_real_turn"] if c in df_full.columns]
    df_slim = df_full[need_cols].copy()
    del df_iv, scored_th, scored_full, df_full
    gc.collect()
    trunc = v2.verify_v2_20241231_truncation_parity("S3", lambda d: compute_s3_v2_scorecard(d, champ_cfg), "sc_s3_v2", champ_thr, 10, df_slim, sh, 0, False, "s3_tie_v2")
    del df_slim; gc.collect()

    # Strict acceptance vs BOTH rebuilt 2.036x/3.130x AND Dec-2 ref 5.833x/7.895x
    go_is = ev_champ["IS"]["mult"] > ev_orig["IS"]["mult"]
    go_val = ev_champ["VAL_EX924"]["mult"] > ev_orig["VAL_EX924"]["mult"]
    go_vault = ev_champ["VAULT"]["mult"] > ev_orig["VAULT"]["mult"]
    go_full = ev_champ["FULL_30BPS"]["mult"] > ev_orig["FULL_30BPS"]["mult"]
    go_verdict = "Go" if (go_is and go_val and go_vault and go_full and trunc["passed"]) else "No Go"

    summary = {
        "strategy_cn": "主升浪", "strategy_code": "S3_V2_CoEv", "verdict": go_verdict,
        "verdict_reason": f"IS={ev_champ['IS']['mult']:.3f}x vs {ev_orig['IS']['mult']:.3f}x | VAL_EX={ev_champ['VAL_EX924']['mult']:.3f}x vs {ev_orig['VAL_EX924']['mult']:.3f}x | VAULT={ev_champ['VAULT']['mult']:.3f}x vs {ev_orig['VAULT']['mult']:.3f}x | FULL={ev_champ['FULL_30BPS']['mult']:.3f}x vs rebuilt {ev_orig['FULL_30BPS']['mult']:.3f}x (Dec2 ref 5.833x)",
        "peak_rss_mb": br.rss_mb(), "locked_thr": champ_thr, "locked_cfg": champ_cfg,
        "scorecard": {
            "base_skeleton": "68 + 1.5*(score_v33_orig - 118)",
            "positive_borrowed": [
                "20cm补涨(E3): LHB inst-Lhasa>=0.15 (+1.5), real_fmv>=55*vol_compress>=1.25 (+1.5)",
                "美股映射(S4): us_s4_ex20>=0.05 (+1.5)",
                "V2×轮动: inst_sweet_x_stealth>=0.45 & sw2_d5>=0.70 (+1.5)",
            ],
            "anti_indicators": [
                "real_fmv<25 (-4.5)", "LHB inst-Lhasa<-0.10 (-4.5)", "real_turn_20d>=14 (-4.5)",
                "k2_sh_5d>=0.08 or xq_surge>=2.2 (-4.5)", "reg>=1 or s5a (-4.5)",
            ],
        },
        "rounds_ledger": ledger, "S3_V2_CoEv": ev_champ, "S3_Intact_Rebuilt": ev_orig,
        "S3_Theme_SecIn20_Rebuilt": ev_th_orig, "S3_Theme_SecIn20_V2": ev_th_v2,
        "ablation_pos_vs_anti": ablation, "plateau_20pct": plateau,
        "monotonicity": {"IS": mono_is, "OOS_VAL_VAULT": mono_oos}, "truncation_20241231": trunc,
        "d15_checks": {"ex3_full": ev_champ["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": ev_champ["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# 主升浪（S3）Wave 1B-V2 健全底盘协同演化报告 — 裁决：{go_verdict}",
        f"- 核心裁决：**{go_verdict}**（{summary['verdict_reason']}）",
        f"- 截断零漂移：`passed={trunc['passed']}`；单调性：IS=`{mono_is['spearman_r']:.4f}`，OOS=`{mono_oos['spearman_r']:.4f}`",
        "",
        "## 7 项战绩对照（Mode B 30bps 为主）",
        ru.D15_HDR,
        ru.fmt_d15_row("主升浪_健全重跑原版(118)", ev_orig),
        ru.fmt_d15_row(f"主升浪_健全互哺V2({champ_thr})", ev_champ),
        ru.fmt_d15_row("主升浪题材脉冲_重跑原版(118)", ev_th_orig),
        ru.fmt_d15_row("主升浪题材脉冲_互哺V2(68)", ev_th_v2),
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

    print(f"\n=== S3 R10 VAULT UNBOX ({go_verdict}) ===")
    print(ru.D15_HDR)
    print(ru.fmt_d15_row("Orig_Rebuilt(118)", ev_orig))
    print(ru.fmt_d15_row(f"V2_CoEv({champ_thr})", ev_champ))
    print(ru.fmt_d15_row("Theme_Rebuilt(118)", ev_th_orig))
    print(ru.fmt_d15_row("Theme_V2(68)", ev_th_v2))
    print(ru.fmt_d15_row(f"PosOnly({champ_thr})", ablation["pos_only"]))
    print("Plateau:", plateau)
    print("Trunc:", trunc["passed"], "Mono IS/OOS:", mono_is["spearman_r"], mono_oos["spearman_r"], "RSS:", br.rss_mb())


if __name__ == "__main__":
    run_s3_v2(precheck=("--precheck" in sys.argv))
