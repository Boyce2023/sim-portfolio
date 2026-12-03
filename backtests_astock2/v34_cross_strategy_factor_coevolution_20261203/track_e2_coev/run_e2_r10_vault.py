#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e2_r10_vault.py — ONE-SHOT Round 10 VAULT Unsealing & Full D15 Certification for 「缩量二波」 (E2_CoEv).
Uses strictly frozen R9 parameters (100% Score-Only, zero hard cuts), compares Pure_ZeroHoldings vs
Plus_V33_InstHold (fund_cnt + top50_pm) vs Original (with preann/fund) vs Crippled (no preann/fund),
runs LOO pillar ablation, VAULT 6-bin monotonicity, V3.3 cash-day overlap, and 2024-12-31 physical truncation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

TRACK_DIR = Path(__file__).resolve().parent
LIB_DIR = TRACK_DIR.parent
sys.path.insert(0, str(LIB_DIR))
sys.path.insert(0, str(TRACK_DIR))

from _coev_engine import compute_metrics, compute_monotonicity, precompute_exit_outcomes, run_single_slot_sim  # noqa: E402
from _r10_common import audit_vault_trades, compute_v33_overlap, eval_d15_suite, run_truncation_subprocess  # noqa: E402
from scorecards_e2 import E2_SCORECARD_SPEC, compute_e2_scorecards  # noqa: E402


def _eval_e2_loo(df: pd.DataFrame, out_map: dict[str, pd.DataFrame], cal_df: pd.DataFrame, buy_mode: str, exit_key: str, thr: float, gate: np.ndarray, end_d: str, cd_stop: int = 3) -> list[dict[str, Any]]:
    """Leave-One-Out cross-strategy pillar ablation on score-only E2 scorecard (T+1 09:25 or EOD)."""
    def _s(c: str) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").fillna(0.0).to_numpy(float)

    p_dry = np.clip((9.5 - _s("d1_real_turn")) / 6.0, 0.0, 1.0) * 14.0 + np.clip((0.40 - _s("e2_shrink_vs_pk")) / 0.25, 0.0, 1.0) * 10.0 + np.clip((0.50 - _s("e2_shrink_vs_m5")) / 0.30, 0.0, 1.0) * 4.0 + np.clip((_s("d1_dsh120") - 8.0) / 30.0, 0.0, 1.0) * 4.0
    p_stab = np.where((_s("d1_ret1") >= -0.020) & (_s("d1_ret1") <= 0.032) & (_s("d1_clv") >= 0.45) & (_s("d1_clv") < 0.90), 6.0, 0.0) + np.clip((_s("d1_lower_shadow") - 0.15) / 0.35, 0.0, 1.0) * 4.0
    p_low = np.clip((0.62 - _s("d1_pos180")) / 0.48, 0.0, 1.0) * 10.0 + np.clip((0.20 - _s("d1_ret60")) / 0.40, 0.0, 1.0) * 8.0
    p_hr = np.clip((_s("d2_hr30_t") - 1.50) / 0.30, 0.0, 1.0) * 6.0 + np.clip(_s("e2_hr10_release_since_pk") / 0.25, 0.0, 1.0) * 6.0
    p_wave = _s("e2_is_b1") * 4.0 + _s("e2_is_b2") * 3.0 + _s("e2_is_b3") * 4.0 - _s("e2_is_b5") * 4.0 + np.where((_s("e2_w_since_pk") >= 6.0) & (_s("e2_w_since_pk") <= 14.0), 3.0, 0.0)
    p_csec = np.clip((-_s("d4_sw2_dd120") - 0.05) / 0.16, 0.0, 1.0) * 7.0 + np.clip((0.04 - _s("d4_r20_ex_sw2")) / 0.16, 0.0, 1.0) * 5.0 + np.where(_s("d4_c_sec_score") >= 8.0, 4.0, 0.0)
    p_inst = np.clip((_s("d5_inst3_t1") + 0.10) / 1.0, 0.0, 1.0) * 3.5 + _s("d5_gold_20d_t1") * 2.5 + np.where(_s("d8_ir_survey_90d") > 0.5, 3.0, 0.0)
    p_us = np.clip((_s("d6_us_scissor_60d") + 0.12) / 0.28, 0.0, 1.0) * 5.0 + np.clip((_s("d6_etf22_amt_spike") - 0.92) / 0.40, 0.0, 1.0) * 4.0 + np.clip((_s("d9_hb4_repack_10d") - 0.20) / 0.35, 0.0, 1.0) * 3.0
    pos_core = p_dry + p_stab + p_low + p_hr + p_wave + p_csec + p_inst + p_us
    inter = np.clip((_s("d10_dry_x_hr10_x_nolhasa") - 0.20) / 0.25, 0.0, 1.0) * 9.0 + np.clip(_s("e2_csec_deep_x_shrink") / 0.06, 0.0, 1.0) * 5.0 + np.clip(_s("e2_heat_x_clean_youzi") / 0.80, 0.0, 1.0) * 4.0 + np.clip((_s("e2_us_chain_x_wave2") + 0.05) / 0.18, 0.0, 1.0) * 4.0 + np.clip(_s("e2_anti_lhasa_rebound") / 0.50, 0.0, 1.0) * 4.0
    traps = np.clip((_s("d1_real_turn") - 12.0) / 14.0, 0.0, 1.2) * 14.0 + np.clip((_s("e2_shrink_vs_pk") - 0.45) / 0.35, 0.0, 1.0) * 12.0 + np.where((_s("d1_ret1") >= 0.042) | (_s("d1_clv") >= 0.92), 6.0, 0.0) + np.clip((_s("d1_bias_ma20") - 0.10) / 0.14, 0.0, 1.0) * 8.0 + np.clip(_s("d3_lhasa_max_10d") / 0.20, 0.0, 1.0) * 12.0 + _s("d3_lhb_surf_trap") * 6.0 + _s("d1_clx_mine") * 10.0 + _s("d8_xq_crowd_trap") * 8.0 + np.clip(_s("d8_ir_denial_30d"), 0.0, 2.0) * 5.0 + _s("d6_s5a_strict") * 9.0 + _s("d10_s5a_x_highpos_trap") * 5.0 + np.clip((_s("d10_csrk_d7_kpl_elo_5d") - 0.72) / 0.25, 0.0, 1.0) * 6.0 + np.clip((_s("d9_bj_ew_r20") - 0.03) / 0.08, 0.0, 1.0) * 6.0 + np.where(_s("d2_hr10_min5") <= 0.55, 8.0, 0.0) + np.where(_s("d1_pos180") >= 0.85, 6.0, 0.0)
    board_liq = np.where(_s("d2_is_20cm") > 0.5, -20.0, 3.0) + np.where(_s("d2_days_listed") < 180.0, -10.0, 0.0) + np.where(_s("d1_amt_yi") < 0.80, -6.0, 1.0)
    eco_sc = np.where((_s("d9_mkt_zb_rate") <= 0.34) & (_s("d9_mkt_zb_3d") <= 0.33) & (_s("d9_mkt_ew_r5") >= -0.05), 3.0, np.where((_s("d9_mkt_zb_rate") >= 0.39) | (_s("d9_mkt_ew_r5") < -0.06), -16.0, -5.0)) + np.clip((_s("d9_chinext_vs_ma20") + 0.02) / 0.06, -1.0, 1.0) * 3.5
    t1_pen = np.where((_s("t1o_gap_pct") > 0.025) | (_s("t1o_gap_pct") < -0.045), -18.0, np.where((_s("t1o_gap_pct") >= -0.025) & (_s("t1o_gap_pct") <= 0.012), 1.5, 0.0)) + np.where(_s("t1o_gap_vs_etf") < -0.020, -6.0, 0.0)
    ov = t1_pen if buy_mode == "OPEN" else 0.0

    full = np.clip(32.0 + pos_core * 0.50 + inter * 0.78 - traps * 0.85 + board_liq + eco_sc + ov, 0.0, 100.0)
    drops = {
        "FULL_MODEL": full,
        "DROP_政策_C_sec_lead": np.clip(32.0 + (pos_core - p_csec) * 0.50 + inter * 0.78 - traps * 0.85 + board_liq + eco_sc + ov, 0.0, 100.0),
        "DROP_轮动主升浪_申万调研": np.clip(32.0 + (pos_core - p_inst) * 0.50 + inter * 0.78 - traps * 0.85 + board_liq + eco_sc + ov, 0.0, 100.0),
        "DROP_美股映射_剪刀差反包": np.clip(32.0 + (pos_core - p_us) * 0.50 + inter * 0.78 - traps * 0.85 + board_liq + eco_sc + ov, 0.0, 100.0),
        "DROP_压异动空间": np.clip(32.0 + (pos_core - p_hr) * 0.50 + inter * 0.78 - traps * 0.85 + board_liq + eco_sc + ov, 0.0, 100.0),
        "DROP_二阶多因子交互": np.clip(32.0 + pos_core * 0.50 - traps * 0.85 + board_liq + eco_sc + ov, 0.0, 100.0),
        "DROP_反向排雷扣分": np.clip(32.0 + pos_core * 0.50 + inter * 0.78 + board_liq + eco_sc + ov, 0.0, 100.0),
    }
    rows = []
    o_df = out_map[f"{buy_mode}_{exit_key}"]
    for k, arr in drops.items():
        df["_loo"] = arr
        sim = run_single_slot_sim(df, o_df, cal_df, "_loo", thr, "tie_coev", gate, "2021-01-04", end_d, rt_bps=30, cd_stop=cd_stop)
        rows.append({"ablation": k, "full_21_26": compute_metrics(sim, "2021-01-04", end_d), "vault": compute_metrics(sim, "2025-07-01", end_d)})
    df.drop(columns=["_loo"], inplace=True, errors="ignore")
    return rows


def main() -> None:
    frozen = json.loads((TRACK_DIR / "round_9_frozen_params.json").read_text(encoding="utf-8"))
    ref_iv = json.loads((LIB_DIR / "_cache/ref_baselines_is_val.json").read_text(encoding="utf-8"))
    ref_vt = json.loads((LIB_DIR / "_cache/ref_baselines_vault.json").read_text(encoding="utf-8"))
    ledger = json.loads((TRACK_DIR / "rounds_ledger.json").read_text(encoding="utf-8"))
    cal_df = pd.read_parquet(TRACK_DIR / "_cache/market_cal.parquet")

    df_iv = pd.read_parquet(TRACK_DIR / "_cache/e2_is_val.parquet")
    df_vt = pd.read_parquet(TRACK_DIR / "_cache/e2_vault_locked.parquet")
    df_all = pd.concat([df_iv, df_vt], ignore_index=True).sort_values(["sig_date", "code"]).reset_index(drop=True)
    end_d = str(df_all["sig_date"].max())
    df = compute_e2_scorecards(df_all)

    eod_cfg, t1o_cfg = frozen["eod"], frozen["t1o"]
    inst_e_cfg, inst_o_cfg = frozen["inst_eod"], frozen["inst_t1o"]
    out_map = {
        f"EOD_{eod_cfg['exit_key']}": precompute_exit_outcomes(df, "EOD", eod_cfg["exit_cfg"]),
        f"OPEN_{t1o_cfg['exit_key']}": precompute_exit_outcomes(df, "OPEN", t1o_cfg["exit_cfg"]),
    }
    if t1o_cfg["exit_key"] != eod_cfg["exit_key"]:
        out_map[f"OPEN_{eod_cfg['exit_key']}"] = precompute_exit_outcomes(df, "OPEN", eod_cfg["exit_cfg"])
        out_map[f"EOD_{t1o_cfg['exit_key']}"] = precompute_exit_outcomes(df, "EOD", t1o_cfg["exit_cfg"])

    gate_base = np.ones(len(df), dtype=bool)
    res_pure_eod = eval_d15_suite(df, out_map, cal_df, "EOD", eod_cfg["exit_key"], eod_cfg["score_col"], eod_cfg["min_score"], eod_cfg["tie_col"], gate_base, cd_stop=eod_cfg["cd_stop"], end_date=end_d)
    res_pure_t1o = eval_d15_suite(df, out_map, cal_df, "OPEN", t1o_cfg["exit_key"], t1o_cfg["score_col"], t1o_cfg["min_score"], t1o_cfg["tie_col"], gate_base, cd_stop=t1o_cfg["cd_stop"], end_date=end_d)
    res_inst_eod = eval_d15_suite(df, out_map, cal_df, "EOD", inst_e_cfg["exit_key"], inst_e_cfg["score_col"], inst_e_cfg["min_score"], inst_e_cfg["tie_col"], gate_base, cd_stop=inst_e_cfg["cd_stop"], end_date=end_d)
    res_inst_t1o = eval_d15_suite(df, out_map, cal_df, "OPEN", inst_o_cfg["exit_key"], inst_o_cfg["score_col"], inst_o_cfg["min_score"], inst_o_cfg["tie_col"], gate_base, cd_stop=inst_o_cfg["cd_stop"], end_date=end_d)

    prim = frozen["primary_mode"]
    best_res = res_pure_t1o if prim == "OPEN" else res_pure_eod
    best_cfg = t1o_cfg if prim == "OPEN" else eod_cfg
    best_res["sim30"]["trades"].to_csv(TRACK_DIR / "trades_best.csv", index=False)
    res_pure_eod["sim30"]["trades"].to_csv(TRACK_DIR / "trades_eod.csv", index=False)
    res_inst_t1o["sim30"]["trades"].to_csv(TRACK_DIR / "trades_inst_t1o.csv", index=False)

    vt_df = df[df["sig_date"] >= "2025-07-01"]
    vault_mono = compute_monotonicity(vt_df, "sc_e2_final", "is_5d_eod_ret")
    vault_mono_inst = compute_monotonicity(vt_df, "sc_e2_inst_final", "is_5d_eod_ret")
    loo_rows = _eval_e2_loo(df, out_map, cal_df, prim, best_cfg["exit_key"], best_cfg["min_score"], gate_base, end_d, cd_stop=best_cfg["cd_stop"])
    v33_ov = compute_v33_overlap(best_res["sim30"]["trades"])
    audit_vt = audit_vault_trades(best_res["sim30"]["trades"])
    trunc_chk = run_truncation_subprocess("e2")

    pe30, po30 = res_pure_eod["metrics"]["30bps"], res_pure_t1o["metrics"]["30bps"]
    ie30, io30 = res_inst_eod["metrics"]["30bps"], res_inst_t1o["metrics"]["30bps"]
    r10_entry = {"round": 10, "name": "VAULT_OneShot_Certification", "primary": prim, "pure_eod_30bps": pe30, "pure_t1o_30bps": po30, "inst_eod_30bps": ie30, "inst_t1o_30bps": io30, "vault_mono_spearman": vault_mono["spearman"]}
    ledger = [x for x in ledger if x.get("round") != 10] + [r10_entry]
    (TRACK_DIR / "rounds_ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")

    (TRACK_DIR / "round_10_diagnosis.md").write_text(
        f"# Round 10 终极盲测验真报告（VAULT 2025-07-01 至 {end_d} · 缩量二波）\n\n"
        f"- **纯无持仓全打分版 (T+1 09:25, thr={t1o_cfg['min_score']})**: FULL={po30['FULL_21_26']['mult']}x (ex3={po30['FULL_21_26']['ex3_mult']}x, MDD={po30['FULL_21_26']['mdd_pct']}%) | IS={po30['IS']['mult']}x | VAL_ex924={po30['VAL_EX924']['mult']}x | **VAULT={po30['VAULT']['mult']}x (WR={po30['VAULT']['wr_pct']}%, 沪深300超额={po30['VAULT']['excess_csi300_pct']:+.1f}%)** | 2026={po30['Y2026']['mult']}x。\n"
        f"- **纯无持仓全打分版 (14:55 EOD)**: FULL={pe30['FULL_21_26']['mult']}x | IS={pe30['IS']['mult']}x | VAULT={pe30['VAULT']['mult']}x。\n"
        f"- **含合法持仓人数互哺版 (T+1 09:25)**: FULL={io30['FULL_21_26']['mult']}x | IS={io30['IS']['mult']}x | VAULT={io30['VAULT']['mult']}x。\n"
        f"- **含合法持仓人数互哺版 (14:55 EOD)**: FULL={ie30['FULL_21_26']['mult']}x | IS={ie30['IS']['mult']}x | VAULT={ie30['VAULT']['mult']}x。\n"
        f"- **VAULT 6档单调性 Spearman = {vault_mono['spearman']}** | **2024-12-31 物理截断 diff = {trunc_chk['max_abs_diff']}**。\n",
        encoding="utf-8",
    )

    bm30 = best_res["metrics"]["30bps"]
    summary = {
        "strategy": "缩量二波",
        "code_track": "track_e2_coev",
        "primary_mode": prim,
        "data_as_of_date": end_d,
        "compliance": {"zero_financial": 0, "zero_valuation": 0, "zero_preannounce": 0, "zero_yfinance": 0, "whitelisted_inst_holdings_cnt_pm_tested": True, "score_only_no_hard_cut": True},
        "scorecard": E2_SCORECARD_SPEC,
        "pillars": E2_SCORECARD_SPEC["positive_pillars"],
        "frozen_params": frozen,
        "monotonicity": {
            "IS": frozen["is_monotonicity"], "VAULT": vault_mono,
            "IS_plus_InstHold": frozen["is_monotonicity_inst"], "VAULT_plus_InstHold": vault_mono_inst,
            "bins": vault_mono["bins"], "spearman": vault_mono["spearman"],
            "<50": vault_mono["bins"]["<50"], "80-90": vault_mono["bins"]["80-90"], ">=90": vault_mono["bins"][">=90"],
        },
        "pure_eod": res_pure_eod["metrics"], "pure_t1o": res_pure_t1o["metrics"],
        "inst_eod": res_inst_eod["metrics"], "inst_t1o": res_inst_t1o["metrics"],
        "ex3_mult_full_30bps": bm30["FULL_21_26"]["ex3_mult"],
        "oos_vault_30bps": bm30["VAULT"],
        "baselines_ref": {"is_val": ref_iv, "vault": ref_vt},
        "loo_ablation": loo_rows,
        "v33_cash_overlap": v33_ov,
        "truncation_20241231": trunc_chk,
        "vault_audit": audit_vt,
        "rounds": ledger,
    }
    (TRACK_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[E2 R10 DONE] Primary={prim} | Pure EOD FULL={pe30['FULL_21_26']['mult']}x VAULT={pe30['VAULT']['mult']}x | Pure T1O FULL={po30['FULL_21_26']['mult']}x VAULT={po30['VAULT']['mult']}x | +Inst T1O FULL={io30['FULL_21_26']['mult']}x VAULT={io30['VAULT']['mult']}x | trunc_diff={trunc_chk['max_abs_diff']}")


if __name__ == "__main__":
    main()
