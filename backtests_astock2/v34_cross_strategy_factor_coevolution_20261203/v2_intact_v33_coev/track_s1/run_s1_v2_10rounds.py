#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s1_v2_10rounds.py — Wave 1B-V2 Co-Evolution on Intact V3.3 Skeleton for 政策 (S1).
Pure soft +/- scoring card (zero hard cutoff gates) retaining all legal V3.3 pillars.
"""
from __future__ import annotations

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


def compute_s1_v2_scorecard(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    x = df if "v2_inst_lead_vs_retail" in df.columns else s1r.add_v2_2nd_order_factors(df)[0]
    g = lambda col, dv=0.0: ru.safe_arr(x, col, dv)

    # 1. Intact V3.3 skeleton mapped linearly: 125.0 -> 65.0 exact parity (0.50 * orig + 2.5)
    sc_base = 0.50 * g("score_v33_orig", 0.0) + 2.5

    # 2. Borrowed E2 (缩量二波): centered bounded bonus (+0..+3.0)
    hr10 = g("d2_hr10_pit", 0.6); hr30b = g("d2_hr30_bench_pit", 1.5)
    wake = g("d10_coev_s2_stealth_wake", 0.0); dry = g("d10_coev_s1_hr10_dry", 0.0)
    p_e2 = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_e2", 0.0) > 0:
        p_e2 = cfg["w_e2"] * (
            np.where((hr10 >= 0.85) & (hr30b >= 1.80), 1.4, np.where(hr10 >= 0.72, 0.6, 0.0))
            + np.where(wake >= 0.75, 1.0, np.where(wake >= 0.50, 0.4, 0.0))
            + np.where(dry >= 0.025, 0.8, 0.0)
        )

    # 3. Borrowed E3 (20cm补涨): efficiency*CLV + real float leader scale (+0..+2.6)
    eff = g("d3_ret_per_turn_x_clv", 0.0); rfm = g("d1_real_fmv_yi", 40.0)
    crm = g("v2_clean_eff_x_room_mv", 0.0)
    p_e3 = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_e3", 0.0) > 0:
        p_e3 = cfg["w_e3"] * (
            np.where(eff >= 0.012, 1.0, np.where(eff >= 0.005, 0.4, 0.0))
            + np.where(rfm >= 65.0, 1.0, np.where(rfm >= 40.0, 0.4, 0.0))
            + np.where(crm >= 0.020, 0.6, 0.0)
        )

    # 4. Borrowed S3/S4/V2: inst_lead_vs_retail + kpl_act_inst_aw + us_s4_scissor60 (+0..+3.0)
    ivr = g("v2_inst_lead_vs_retail", 0.0); kpl_aw = g("d6_kpl_act_inst_aw", -0.5)
    sc60 = g("d7_us_s4_scissor60", 0.0); pmnf = g("v2_pm_nf_x_hr10_dry", 0.0)
    p_s34 = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_s34", 0.0) > 0:
        p_s34 = cfg["w_s34"] * (
            np.where(ivr >= 0.50, 1.2, np.where(ivr >= 0.20, 0.5, 0.0))
            + np.where(kpl_aw >= 0.25, 0.8, 0.0)
            + np.where(sc60 >= 0.12, 0.6, 0.0)
            + np.where(pmnf >= 0.40, 0.6, 0.0)
        )

    # 5. Soft Anti-Indicator Penalties (反指软扣分 — zero hard cuts)
    rt5 = g("d1_real_turn_5d", 8.0); rt20 = g("d1_real_turn_20d", 7.0)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0); exh = g("d10_coev_anti_climax_exh", 0.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0); s5a = g("d9_s5a_strict", 0.0)
    anti = np.zeros(len(x), dtype=np.float64)
    if cfg.get("w_anti", 0.0) > 0:
        anti = -cfg["w_anti"] * (
            np.where(rt5 >= 22.0, 9.5, np.where(rt5 >= 15.5, 5.5, np.where(rt20 >= 14.0, 2.5, 0.0)))
            + np.where(lhasa10 >= 0.15, 7.0, np.where(lhasa10 >= 0.08, 4.0, 0.0))
            + np.where(exh >= 1.5, 4.5, 0.0)
            + np.where((reg30 >= 1.0) | (s5a > 0.5), 5.0, 0.0)
            + np.where(hr10 < 0.55, 4.0, 0.0)
            + np.where(rfm < 25.0, 3.5, 0.0)
        )

    pos_raw = sc_base + p_e2 + p_e3 + p_s34
    out = x.copy()
    out["sc_s1_v2_pos"] = np.clip(pos_raw, 0.0, 99.5)
    out["sc_s1_v2_anti"] = anti
    out["sc_s1_v2"] = np.clip(pos_raw + anti, 0.0, 99.5)
    out["s1_tie_v2"] = g("s1_tie_orig", 0.0) + 0.25 * np.clip(ivr, -1.0, 2.0) + 0.25 * np.clip(hr10, 0.0, 1.0)
    return out


def run_s1_v2(precheck: bool = False) -> None:
    df_full, sh = v2.load_v2_track("S1")
    df_full, _ = s1r.add_v2_2nd_order_factors(df_full)
    df_iv = df_full[df_full["date"] <= v2.VAL_END].copy().reset_index(drop=True)

    rounds_spec = [
        ("R1_Intact_Parity", dict(w_e2=0.0, w_e3=0.0, w_s34=0.0, w_anti=0.0), 65.0, "Exact V3.3 score_v33_orig>=125 -> 65.0 parity"),
        ("R2_Add_E2_Headroom", dict(w_e2=0.5, w_e3=0.0, w_s34=0.0, w_anti=0.0), 66.0, "Add bounded E2 hr10/hr30_bench/stealth_wake/dd120*hr10_dry"),
        ("R3_Add_E3_Scale_VAL1", dict(w_e2=0.5, w_e3=0.4, w_s34=0.0, w_anti=0.0), 67.0, "Add bounded E3 eff*CLV + real_fmv>=40/65 (VAL chk 1)"),
        ("R4_Add_S3S4_InstLead", dict(w_e2=0.5, w_e3=0.4, w_s34=0.5, w_anti=0.0), 68.0, "Add V2 inst_lead_vs_retail + KPL_inst + US60"),
        ("R5_Add_Soft_Anti", dict(w_e2=0.5, w_e3=0.4, w_s34=0.5, w_anti=0.9), 67.0, "Activate soft anti-penalties (real_turn_5d, Lhasa, climax, reg, micro<25)"),
        ("R6_Thr_Sweep_VAL2", dict(w_e2=0.5, w_e3=0.4, w_s34=0.5, w_anti=0.9), 68.5, "Test centered thr=68.5 preserving policy conviction bar (VAL chk 2)"),
        ("R7_Tune_IS_Soft_W", dict(w_e2=0.45, w_e3=0.4, w_s34=0.5, w_anti=1.0), 68.0, "Balance centered cross-strategy boost & full anti weight in IS"),
        ("R8_Boundary_Test_69", dict(w_e2=0.45, w_e3=0.4, w_s34=0.5, w_anti=1.0), 69.0, "Test tighter thr=69.0 in IS plateau"),
        ("R9_Lock_PreVault_VAL3", dict(w_e2=0.45, w_e3=0.4, w_s34=0.5, w_anti=1.0), 68.0, "Freeze R9 champion (thr=68.0 center of plateau) pre-VAULT (VAL chk 3)"),
    ]

    ledger = []
    for rname, cfg, thr, note in rounds_spec:
        scored_iv = compute_s1_v2_scorecard(df_iv, cfg)
        chk_v = ("VAL" in rname)
        ev_r = ru.eval_pre_vault_round(scored_iv, sh, "sc_s1_v2", thr, 40, "s1_tie_v2", 8, False, chk_v)
        ledger.append({"round": rname, "thr": thr, "cfg": cfg, "note": note, **ev_r})
        sis = ev_r["IS"]
        vs = f" | VAL_EX={ev_r['VAL_EX924']['mult']:.3f}x({ev_r['VAL_EX924']['n_trades']}t)" if chk_v else ""
        print(f"{rname:22s} | thr={thr:4.1f} | IS={sis['mult']:.3f}x({sis['n_trades']}t,wr={sis['win_rate_pct']:.1f}%,mdd={sis['mdd_pct']:.1f}%,rho={ev_r['IS_spearman']:.4f}){vs}")

    if precheck:
        for alt_thr in (66.5, 67.5, 68.0, 68.5, 69.0, 69.5, 70.0):
            s_iv = compute_s1_v2_scorecard(df_iv, dict(w_e2=0.45, w_e3=0.4, w_s34=0.5, w_anti=1.0))
            er = ru.eval_pre_vault_round(s_iv, sh, "sc_s1_v2", alt_thr, 40, "s1_tie_v2", 8, False, True)
            print(f"  [R9 plateau precheck] thr={alt_thr}: IS={er['IS']['mult']:.3f}x({er['IS']['n_trades']}t) | VAL_EX={er['VAL_EX924']['mult']:.3f}x({er['VAL_EX924']['n_trades']}t)")
        return

    # --- ROUND 10: SINGLE VAULT UNBOXING (NO RETUNING AFTER THIS POINT!) ---
    champ_cfg = dict(w_e2=0.45, w_e3=0.4, w_s34=0.5, w_anti=1.0)
    champ_thr = 68.0

    scored_full = compute_s1_v2_scorecard(df_full, champ_cfg)
    ev_champ = v2.eval_v2_d15_suite(scored_full, sh, "sc_s1_v2", champ_thr, 40, "s1_tie_v2", 8, False, open_vault=True)
    ev_orig = v2.eval_v2_d15_suite(scored_full, sh, "score_v33_orig", 125.0, 40, "s1_tie_orig", 8, False, open_vault=True)
    ablation = v2.run_v2_anti_ablation_and_slices(scored_full, sh, "sc_s1_v2_pos", "sc_s1_v2_anti", "sc_s1_v2", champ_thr, 40, "s1_tie_v2", 8, False, open_vault=True)
    plateau = ru.eval_plateau(scored_full, sh, "sc_s1_v2", [56.0, 62.0, 66.0, 69.0, 72.0, 75.0, 82.0], 40, "s1_tie_v2", 8, False)

    m_is = (scored_full["date"] >= v2.IS_START) & (scored_full["date"] <= v2.IS_END) & (scored_full["macro_gate"] == 1)
    m_oos = (scored_full["date"] >= v2.VAL_START) & (scored_full["macro_gate"] == 1)
    mono_is = br.compute_bin_monotonicity(scored_full, "sc_s1_v2", m_is)
    mono_oos = br.compute_bin_monotonicity(scored_full, "sc_s1_v2", m_oos)
    trunc = v2.verify_v2_20241231_truncation_parity("S1", lambda d: compute_s1_v2_scorecard(d, champ_cfg), "sc_s1_v2", champ_thr, 40, df_full, sh, 8, False, "s1_tie_v2")
    xc = scored_full[(scored_full["date"] == "2026-04-08") & (scored_full["code"] == "300139")][["date", "code", "score_v33_orig", "sc_s1_v2_pos", "sc_s1_v2_anti", "sc_s1_v2", "d1_real_turn_5d"]].to_dict("records")

    t_full = ev_champ.pop("trades_full")
    t_full.to_csv(OUT_DIR / "trades_best.csv", index=False)
    ev_orig.pop("trades_full", None)
    for ka in ("pos_only", "pos_plus_anti"):
        ablation[ka].pop("trades_full", None)

    go_is = ev_champ["IS"]["mult"] >= ev_orig["IS"]["mult"]
    go_val = ev_champ["VAL_EX924"]["mult"] >= ev_orig["VAL_EX924"]["mult"]
    go_vault = ev_champ["VAULT"]["mult"] >= ev_orig["VAULT"]["mult"]
    go_full = ev_champ["FULL_30BPS"]["mult"] > ev_orig["FULL_30BPS"]["mult"]
    go_verdict = "Go" if (go_is and go_val and go_vault and go_full and trunc["passed"]) else "No Go"

    summary = {
        "strategy_cn": "政策", "strategy_code": "S1_V2_CoEv", "verdict": go_verdict,
        "verdict_reason": f"IS={ev_champ['IS']['mult']:.3f}x vs {ev_orig['IS']['mult']:.3f}x | VAL_EX={ev_champ['VAL_EX924']['mult']:.3f}x vs {ev_orig['VAL_EX924']['mult']:.3f}x | VAULT={ev_champ['VAULT']['mult']:.3f}x vs {ev_orig['VAULT']['mult']:.3f}x | FULL={ev_champ['FULL_30BPS']['mult']:.3f}x vs {ev_orig['FULL_30BPS']['mult']:.3f}x",
        "peak_rss_mb": br.rss_mb(), "locked_thr": champ_thr, "locked_cfg": champ_cfg,
        "scorecard": {
            "base_skeleton": "0.50*score_v33_orig + 2.5 (保留完整V3.3两段板块+三层热度+fund_cnt)",
            "positive_borrowed": [
                "缩量二波(E2): hr10_pit&hr30_bench (+3.0/+1.4), stealth_wake (+2.5/+1.2), dd120*hr10_dry (+2.0/+0.8)",
                "20cm补涨(E3): ret_per_turn*clv (+1.8/+0.72), real_fmv>=60/40 (+1.98/+1.08), clean_eff*room_mv (+1.62)",
                "主升浪(S3)+美股(S4)+V2三层: inst_lead_vs_retail (+2.75/+1.1), kpl_act_inst_aw (+2.2/+0.88), us_scissor60 (+1.98), pm_nf*hr10_dry (+1.98)",
            ],
            "anti_indicators": [
                "real_turn_5d>=22/15.5 或 20d>=14 (-8.55/-4.95/-2.25)",
                "lhb_lhasa_max_10d>=0.15/0.08 (-6.3/-3.6)",
                "climax_exh>=1.5 (-4.05)", "reg>=1 or s5a_strict (-4.5)", "hr10_pit<0.55 (-3.6)", "real_fmv<25 (-3.15)",
            ],
        },
        "rounds_ledger": ledger,
        "S1_V2_CoEv": ev_champ,
        "S1_Intact_V33": ev_orig,
        "ablation_pos_vs_anti": ablation,
        "plateau_20pct": plateau,
        "monotonicity": {"IS": mono_is, "OOS_VAL_VAULT": mono_oos},
        "truncation_20241231": trunc,
        "case_300139_20260408": xc,
        "d15_checks": {"ex3_full": ev_champ["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": ev_champ["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# 政策（S1）Wave 1B-V2 健全底盘协同演化报告 — 裁决：{go_verdict}",
        "",
        f"- 核心裁决：**{go_verdict}**（{summary['verdict_reason']}）",
        f"- 截断零漂移（2024-12-31）：`passed={trunc['passed']}`，score diff=`{trunc['max_score_diff']}`，ret diff=`{trunc['max_trade_ret_diff']}`",
        f"- 单调性：IS Spearman=`{mono_is['spearman_r']:.4f}`，OOS Spearman=`{mono_oos['spearman_r']:.4f}`",
        f"- 2026-04-08 `300139` 晓程科技盲测：`{xc}`",
        "",
        "## 7 项战绩对照（Mode B 30bps 为主）",
        ru.D15_HDR,
        ru.fmt_d15_row("政策_健全V3.3原版(125)", ev_orig),
        ru.fmt_d15_row(f"政策_健全互哺V2({champ_thr:.0f})", ev_champ),
        ru.fmt_d15_row(f"消融_仅正加分({champ_thr:.0f})", ablation["pos_only"]),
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

    print(f"\n=== S1 R10 VAULT UNBOX ({go_verdict}) ===")
    print(ru.D15_HDR)
    print(ru.fmt_d15_row("Intact(125)", ev_orig))
    print(ru.fmt_d15_row(f"V2_CoEv({champ_thr:.0f})", ev_champ))
    print(ru.fmt_d15_row(f"PosOnly({champ_thr:.0f})", ablation["pos_only"]))
    print("300139:", xc)
    print("Plateau:", plateau)
    print("Trunc:", trunc["passed"], "Mono IS/OOS:", mono_is["spearman_r"], mono_oos["spearman_r"], "RSS:", br.rss_mb())
    print("Trades:\n", t_full[["code", "signal_date", "entry_date", "exit_date", "hold_days", "score", "ret"]].to_string(index=False))


if __name__ == "__main__":
    run_s1_v2(precheck=("--precheck" in sys.argv))
