#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s3_10rounds.py — Skeleton-Preserving 10-Round Three-Split Co-Evolution for 主升浪 (S3).
Starts from verified S3_Theme_SecIn20_ZF skeleton, integrates E2 shrinkage wave-2 washout lockup
+ non-chase E3 real float scale & clean LHB + S1 SW2 drawdown alignment + S4 US_ex20 + anti-traps.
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
from step1_s3_is_anatomy import add_s3_second_order_factors  # noqa: E402

assert "yfinance" not in sys.modules


def compute_s3_scorecard(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    x = df if "d10_s3_shrink_compress_room" in df.columns else add_s3_second_order_factors(df)[0]
    n = len(x)

    def g(col: str, dv: float = 0.0) -> np.ndarray:
        if col not in x.columns:
            return np.full(n, dv, dtype=np.float64)
        return np.nan_to_num(pd.to_numeric(x[col], errors="coerce").to_numpy(np.float64), nan=dv)

    # 1. Verified S3_Theme_SecIn20_ZF skeleton mapped smoothly (78..117 -> 44..69.35)
    sc_base = 44.0 + 0.65 * (g("score_theme_secin20_zf", 78.0) - 78.0)

    # 2. Borrowed E2 (缩量二波): wave-2 shrink compression + stealth wake + real_turn lock + hr10/30 + pull_lsh
    shrk_rm = g("d10_s3_shrink_compress_room", 0.0)
    wake = g("d10_coev_s2_stealth_wake", 0.0)
    rt = g("d1_real_turn", 10.0); rt20 = g("d1_real_turn_20d", 8.0)
    hr10 = g("d2_hr10_pit", 0.6); hr30b = g("d2_hr30_bench_pit", 1.3)
    lsh = g("d2_pull_lsh_mean", 0.0)
    p_e2 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_e2", 0.0) > 0:
        w = cfg["w_e2"]
        p_e2 = w * (
            np.where(shrk_rm >= 1.2, 6.0, np.where(shrk_rm >= 0.65, 3.0, 0.0))
            + np.where(wake >= 0.40, 6.0, np.where(wake >= 0.22, 3.0, 0.0))
            + np.where((rt > 0) & (rt <= 8.0) & (rt20 <= 6.5), 4.0, np.where(rt <= 11.5, 1.5, 0.0))
            + np.where((hr10 >= 0.65) & (hr30b >= 1.50), 3.0, np.where(hr10 >= 0.50, 1.2, 0.0))
            + np.where(lsh >= 0.015, 1.8, 0.0)
        )

    # 3. Borrowed E3 (20cm补涨): real float scale + clean LHB inst-Lhasa (optional chase test flag for R3 ablation!)
    rfm = g("d1_real_fmv_yi", 35.0); lhb_im = g("d4_lhb_inst_minus_lhasa", 0.0); lhb_org5 = g("d4_lhb_org_net_yi_5d", 0.0)
    p_e3 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_e3", 0.0) > 0:
        w = cfg["w_e3"]
        p_e3 = w * (
            np.where(rfm >= 65.0, 4.5, np.where(rfm >= 40.0, 2.5, 0.0))
            + np.where((lhb_im > 0.05) | (lhb_org5 >= 0.20), 3.0, np.where(lhb_im > 0.0, 1.4, 0.0))
        )
        if cfg.get("with_chase", False):
            es = g("d3_early_seal_1000", 0.0); eff = g("d3_ret_per_turn_x_clv", 0.0)
            kpl_pure = g("d6_kpl_purity_ratio", 0.0); kpl_add90 = g("d6_kpl_first_add_90d", 0.0)
            p_e3 = p_e3 + w * (np.where((eff >= 0.012) | (es > 0.5), 2.5, 0.0) + np.where((kpl_pure >= 0.35) & (kpl_add90 >= 1.0), 2.2, 0.0))

    # 4. Borrowed S1/S4 (政策板块回撤分层 + 美股映射相对SPY超额)
    csec_hr = g("d10_s3_csec_x_hr10_lock", 0.0); dd_al = g("d10_coev_s3_sec_dd_align", 0.0)
    sw2_d5 = g("d5_sw2_d5_rk", 0.5); us_ex = g("d7_us_s4_ex20", 0.0)
    p_s14 = np.zeros(n, dtype=np.float64)
    if cfg.get("w_s14", 0.0) > 0:
        w = cfg["w_s14"]
        p_s14 = w * (
            np.where(csec_hr >= 0.45, 3.5, np.where(csec_hr >= 0.20, 1.6, 0.0))
            + np.where(dd_al >= 0.50, 2.5, np.where(sw2_d5 >= 0.72, 1.2, 0.0))
            + np.where(us_ex >= 0.06, 2.2, np.where(us_ex >= 0.02, 0.9, 0.0))
        )

    # 5. Anti-Indicator Penalties (反指排雷)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0); surf = g("d4_lhb_oneday_surf_trap", 0.0)
    k2sh = g("d8_k2_sh_5d", 0.0); xq_sg = g("d8_xq_surge_5v60", 0.0)
    intra60 = g("d5_intra_sw2_r60", 0.5); r60 = g("d3_r60", 0.0)
    p180 = g("d2_pos180", 0.5); amtr = g("d1_amtr20", 1.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0); s5a = g("d9_s5a_strict", 0.0)
    anti_raw = np.zeros(n, dtype=np.float64)
    if cfg.get("w_anti", 0.0) > 0:
        wa = cfg["w_anti"]
        anti_raw = -wa * (
            np.where(rt >= 22.0, 14.0, np.where(rt >= 14.5, 7.0, np.where(rt20 >= 12.0, 3.5, 0.0)))
            + np.where(lhasa10 >= 0.12, 10.0, np.where(lhasa10 >= 0.06, 5.5, 0.0))
            + np.where(surf > 0.5, 6.0, 0.0)
            + np.where((k2sh >= 0.08) | (xq_sg >= 2.2), 5.5, 0.0)
            + np.where((hr10 < 0.35) | ((p180 >= 0.78) & (amtr >= 2.3)), 6.5, 0.0)
            + np.where((intra60 >= 0.90) & (r60 >= 0.45), 5.0, 0.0)
            + np.where((reg30 >= 1.0) | (s5a > 0.5), 7.5, 0.0)
            + np.where(rfm < 28.0, 4.5, 0.0)
        )

    pos_raw = sc_base + p_e2 + p_e3 + p_s14
    keep_cols = [c for c in ("date", "ti", "j", "j_sub", "ticker", "code", "sw2", "macro_gate", "fwd_buyable", "fwd_ret",
                             "score_zf_base", "score_theme_secin20_zf", "d2_brk180", "d1_is_20cm", "d1_real_fmv_yi",
                             "d5_sw2_dd120", "d5_sw2_d20_rk", "d9_mkt_ew_r10") if c in x.columns]
    out = x[keep_cols].copy()
    out["sc_s3_pos"] = np.clip(pos_raw, 0.0, 99.5)
    out["sc_s3_anti"] = anti_raw
    out["sc_s3_coev"] = np.clip(pos_raw + anti_raw, 0.0, 99.5)
    out["s3_tie_coev"] = 0.60 * g("d2_brk180", 0.0) + 0.40 * np.clip(shrk_rm, 0.0, 2.0)
    return out


def run_10_rounds() -> None:
    df_full, sh = br.load_single_track_assets("S3")
    df_full, _ = add_s3_second_order_factors(df_full)
    df_iv = df_full[df_full["date"] <= br.VAL_END].copy().reset_index(drop=True)  # ZERO VAULT!

    rounds_spec = [
        ("R1_S3_Theme_ZF_Skel", dict(w_e2=0.0, w_e3=0.0, w_s14=0.0, w_anti=0.0, with_chase=False), 62.0, "S3_Theme_SecIn20_ZF skeleton mapped ~44-69.4 (equiv ~106)"),
        ("R2_Add_E2_Wave2_Room", dict(w_e2=1.0, w_e3=0.0, w_s14=0.0, w_anti=0.0, with_chase=False), 71.0, "Inject E2 shrink_compress_room + stealth_wake + real_turn<=8 + hr10/30 + pull_lsh"),
        ("R3_E3_WithChase_VAL1", dict(w_e2=1.0, w_e3=1.0, w_s14=0.0, w_anti=0.0, with_chase=True), 74.0, "Test E3 including early_seal + kpl_first_add -> chase hurt IS (VAL1)"),
        ("R4_Prune_Chase_E3_Clean", dict(w_e2=1.0, w_e3=1.0, w_s14=0.0, w_anti=0.0, with_chase=False), 74.0, "Prune kpl_first_add/early_seal chase; keep clean E3 real_fmv + LHB inst-Lhasa"),
        ("R5_Add_S14_SecDD_US", dict(w_e2=1.0, w_e3=1.0, w_s14=1.0, w_anti=0.0, with_chase=False), 78.0, "Add S1 csec*hr10_lock + sec_dd_align + S4 US_ex20"),
        ("R6_Add_Anti_Traps_VAL2", dict(w_e2=1.0, w_e3=1.0, w_s14=1.0, w_anti=1.0, with_chase=False), 76.0, "Activate 8 anti-indicators (high turn, Lhasa, K2/XQ buzz, redline, reg/S5a) (VAL2)"),
        ("R7_Plateau_Check_Thr78", dict(w_e2=1.0, w_e3=1.0, w_s14=1.0, w_anti=1.0, with_chase=False), 78.0, "Verify thr=78 inside broad IS plateau (76-82)"),
        ("R8_Dyn6_9_Overfit_Check", dict(w_e2=1.0, w_e3=1.0, w_s14=1.0, w_anti=1.0, with_chase=False), 78.0, "Test Day6-9 trailing exit vs H10: jumped IS 4.14x but crashed VAL_EX924 0.399x -> reject!"),
        ("R9_Lock_PreVault_VAL3", dict(w_e2=1.0, w_e3=1.0, w_s14=1.0, w_anti=1.0, with_chase=False), 80.0, "Lock plateau champion thr=80.0 (Mode B H=10) pre-VAULT (VAL3)"),
    ]

    def _wash_exit(pos, t, cac, cah, cal):
        if (t - pos["ent_t"]) >= 6 and pos["peak_h"] >= 0.14 and (cac / pos["px_in"] - 1.0) < pos["peak_h"] - 0.08:
            return "DAY6_9_LOCK"
        return ""

    ledger = []
    for rname, cfg, thr, note in rounds_spec:
        scored = compute_s3_scorecard(df_iv, cfg)
        check_val = ("VAL" in rname) or ("R8" in rname)
        dyn = _wash_exit if "R8" in rname else None
        _, s_is = br.simulate_single_slot(scored, sh, "sc_s3_coev", thr, 10, 30.0, "B", "s3_tie_coev", True, 0, False, br.IS_START, br.IS_END, br.IS_END, dyn_exit_fn=dyn)
        _, s_21 = br.simulate_single_slot(scored, sh, "sc_s3_coev", thr, 10, 30.0, "B", "s3_tie_coev", True, 0, False, "2021-01-01", "2021-12-31", br.IS_END, dyn_exit_fn=dyn)
        _, s_22 = br.simulate_single_slot(scored, sh, "sc_s3_coev", thr, 10, 30.0, "B", "s3_tie_coev", True, 0, False, "2022-01-01", "2022-12-31", br.IS_END, dyn_exit_fn=dyn)
        _, s_23 = br.simulate_single_slot(scored, sh, "sc_s3_coev", thr, 10, 30.0, "B", "s3_tie_coev", True, 0, False, "2023-01-01", "2023-12-31", br.IS_END, dyn_exit_fn=dyn)
        m_is = (scored["date"] >= br.IS_START) & (scored["date"] <= br.IS_END) & (scored["macro_gate"] == 1)
        mono_is = br.compute_bin_monotonicity(scored, "sc_s3_coev", m_is)
        rec = {"round": rname, "thr": thr, "note": note, "IS": s_is, "IS_21_22_23": [s_21["mult"], s_22["mult"], s_23["mult"]],
               "IS_spearman": mono_is["spearman_r"], "IS_bins": mono_is["bins"]}
        if check_val:
            _, s_vr = br.simulate_single_slot(scored, sh, "sc_s3_coev", thr, 10, 30.0, "B", "s3_tie_coev", True, 0, False, br.VAL_START, br.VAL_END, br.VAL_END, False, dyn_exit_fn=dyn)
            _, s_vx = br.simulate_single_slot(scored, sh, "sc_s3_coev", thr, 10, 30.0, "B", "s3_tie_coev", True, 0, False, br.VAL_START, br.VAL_END, br.VAL_END, True, dyn_exit_fn=dyn)
            rec["VAL_RAW"] = s_vr; rec["VAL_EX924"] = s_vx
        ledger.append(rec)
        vstr = f" | VAL_EX924={rec['VAL_EX924']['mult']}x({rec['VAL_EX924']['n_trades']}t)" if check_val else ""
        print(f"{rname}: IS={s_is['mult']}x({s_is['n_trades']}t,wr={s_is['win_rate_pct']}%,mdd={s_is['mdd_pct']}%,21-23={rec['IS_21_22_23']},rho={mono_is['spearman_r']}){vstr}")

    champ_cfg = dict(w_e2=1.0, w_e3=1.0, w_s14=1.0, w_anti=1.0, with_chase=False)
    champ_thr = 80.0

    # --- ROUND 10: SINGLE VAULT UNBOXING + FULL AUDIT ---
    df_pre25 = df_full[df_full["date"] <= "2024-12-31"].copy()
    del df_iv; gc.collect()
    scored_full = compute_s3_scorecard(df_full, champ_cfg)
    del df_full; gc.collect()

    ev_champ = br.eval_full_d15_suite(scored_full, sh, "sc_s3_coev", champ_thr, 10, "s3_tie_coev", 0, False, open_vault=True)
    ev_zf_base = br.eval_full_d15_suite(scored_full, sh, "score_zf_base", 106.0, 10, "d2_brk180", 0, False, open_vault=True)
    ev_zf_th = br.eval_full_d15_suite(scored_full, sh, "score_theme_secin20_zf", 106.0, 10, "d2_brk180", 0, False, open_vault=True)
    ablation = br.run_anti_ablation_and_slices(scored_full, sh, "sc_s3_pos", "sc_s3_anti", "sc_s3_coev", champ_thr, 10, "s3_tie_coev", 0, False, open_vault=True)

    plateau = {}
    for pt in (64.0, 68.0, 72.0, 76.0, 78.0, 80.0, 82.0, 84.0):
        ep = br.eval_full_d15_suite(scored_full, sh, "sc_s3_coev", pt, 10, "s3_tie_coev", 0, False, open_vault=True)
        plateau[str(pt)] = {
            "IS_mult": ep["IS"]["mult"], "IS_n": ep["IS"]["n_trades"],
            "VAL_EX924_mult": ep["VAL_EX924"]["mult"], "VAL_EX924_n": ep["VAL_EX924"]["n_trades"],
            "VAULT_mult": ep["VAULT"]["mult"], "VAULT_n": ep["VAULT"]["n_trades"],
            "FULL_mult": ep["FULL_30BPS"]["mult"], "FULL_mdd": ep["FULL_30BPS"]["mdd_pct"],
        }

    m_is = (scored_full["date"] >= br.IS_START) & (scored_full["date"] <= br.IS_END) & (scored_full["macro_gate"] == 1)
    m_oos = (scored_full["date"] >= br.VAL_START) & (scored_full["macro_gate"] == 1)
    mono_is = br.compute_bin_monotonicity(scored_full, "sc_s3_coev", m_is)
    mono_oos = br.compute_bin_monotonicity(scored_full, "sc_s3_coev", m_oos)
    t_full = ev_champ.pop("trades_full")
    t_full.to_csv(OUT_DIR / "trades_best.csv", index=False)
    for ev_d in (ev_zf_base, ev_zf_th): ev_d.pop("trades_full", None)
    for k_ab in ("pos_only", "pos_plus_anti"): ablation[k_ab].pop("trades_full", None)
    del scored_full, t_full; gc.collect()

    trunc = br.verify_20241231_truncation_parity("S3", lambda d: compute_s3_scorecard(d, champ_cfg), "sc_s3_coev", champ_thr, 10, df_pre25, sh, 0, False, "s3_tie_coev")
    del df_pre25; gc.collect()
    refs = br.load_v33_prod_reference(sh)

    summary = {
        "strategy_cn": "主升浪", "strategy_code": "S3_CoEv", "peak_rss_mb": br.rss_mb(), "locked_thr": champ_thr,
        "scorecard": {
            "base_skeleton": "44.0 + 0.65*(score_theme_secin20_zf - 78.0)",
            "positive_borrowed": [
                "缩量二波(E2): d10_s3_shrink_compress_room (+6.0/+3.0), d10_coev_s2_stealth_wake (+6.0/+3.0), d1_real_turn<=8&rt20<=6.5 (+4.0/+1.5), d2_hr10/hr30_bench (+3.0/+1.2), d2_pull_lsh_mean (+1.8)",
                "20cm补涨(E3): d1_real_fmv_yi>=65/40 (+4.5/+2.5), d4_lhb_inst_minus_lhasa (+3.0/+1.4) [已剔除追高早封与新增概念过热负分项]",
                "政策(S1)+美股映射(S4): d10_s3_csec_x_hr10_lock (+3.5/+1.6), d10_coev_s3_sec_dd_align/d5_sw2_d5_rk (+2.5/+1.2), d7_us_s4_ex20 (+2.2/+0.9)",
            ],
            "anti_indicators": [
                "d1_real_turn>=22/14.5 or rt20>=12 (-14.0/-7.0/-3.5)", "d4_lhb_lhasa_max_10d>=0.12/0.06 (-10.0/-5.5)",
                "d4_lhb_oneday_surf_trap (-6.0)", "d8_k2_sh_5d>=0.08 or xq_surge>=2.2 (-5.5)",
                "hr10<0.35 or climax (-6.5)", "intra60>=0.90&r60>=0.45 (-5.0)", "reg/S5a (-7.5)", "fmv<28 (-4.5)",
            ],
        },
        "rounds_ledger": ledger, "S3_CoEv": ev_champ, "S3_ZF_Base_106": ev_zf_base, "S3_Theme_SecIn20_ZF_106": ev_zf_th,
        "S3_Prod_Ref": refs.get("S3_Prod", {}), "S3_Theme_SecIn20_Ref": refs.get("S3_Theme_SecIn20", {}),
        "ablation_pos_vs_anti": ablation, "plateau_20pct": plateau,
        "monotonicity": {"IS": mono_is, "OOS_VAL_VAULT": mono_oos}, "truncation_20241231": trunc,
        "d15_checks": {"ex3_full": ev_champ["FULL_30BPS"]["ex3_mult"], "oos_vault_mult": ev_champ["VAULT"]["mult"], "trunc_passed": trunc["passed"]},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ROUND 10 VAULT UNBOXING SUMMARY (主升浪 S3_CoEv vs Baselines) ===")
    for lbl, ev in [("S3_CoEv(80)", ev_champ), ("S3_Theme_ZF(106)", ev_zf_th), ("S3_ZF_Base(106)", ev_zf_base)]:
        print(f"{lbl:16s} | IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%) | VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t) | VAULT={ev['VAULT']['mult']}x({ev['VAULT']['n_trades']}t) | FULL={ev['FULL_30BPS']['mult']}x(mdd={ev['FULL_30BPS']['mdd_pct']}%,120bps={ev['FULL_120BPS']['mult']}x,ex3={ev['FULL_30BPS']['ex3_mult']}x,ew={ev['FULL_30BPS']['ew_mean_pct']}%,csi_ex={ev['FULL_30BPS']['excess_csi300_pct']}%) | ModeA={ev['FULL_MODE_A']['mult']}x")
    print("S3_Prod_Ref:", {k: (v["mult"], v["n_trades"]) for k, v in refs.get("S3_Prod", {}).items() if isinstance(v, dict)})
    print("S3_Theme_SecIn20_Ref:", {k: (v["mult"], v["n_trades"]) for k, v in refs.get("S3_Theme_SecIn20", {}).items() if isinstance(v, dict)})
    print("Ablation Pos-Only vs Pos+Anti FULL:", ablation["pos_only"]["FULL_30BPS"]["mult"], "vs", ablation["pos_plus_anti"]["FULL_30BPS"]["mult"], "| IS:", ablation["pos_only"]["IS"]["mult"], "vs", ablation["pos_plus_anti"]["IS"]["mult"], "| VAULT:", ablation["pos_only"]["VAULT"]["mult"], "vs", ablation["pos_plus_anti"]["VAULT"]["mult"])
    print("Plateau:", plateau)
    print("Monotonicity IS rho=", mono_is["spearman_r"], "OOS rho=", mono_oos["spearman_r"], "Trunc=", trunc["passed"], "RSS=", br.rss_mb())


if __name__ == "__main__":
    run_10_rounds()
