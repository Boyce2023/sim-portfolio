#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_s1_is_anatomy.py — Strictly IS (2021-2023) + VAL (<=2025-06-30) Diagnosis for 政策 Co-Evolution (ZERO VAULT)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_V34 = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_V34))

import v3_coev_factor_bridge as br  # noqa: E402


def add_s1_second_order_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    x = df.copy()
    rt = np.nan_to_num(x["d1_real_turn"].to_numpy(np.float64), nan=10.0)
    nolh = np.clip(1.0 - x["d4_lhb_lhasa_max_10d"].to_numpy(np.float64), 0.0, 1.0)
    hr10 = np.clip(np.nan_to_num(x["d2_hr10_pit"].to_numpy(np.float64), nan=0.6), 0.0, 1.2)
    dd120 = np.clip(-x["d2_dd120_s1"].to_numpy(np.float64), 0.0, 0.6)
    dd60 = np.clip(-x["d2_dd60_s1"].to_numpy(np.float64), 0.0, 0.5)
    csec = np.clip(x["d5_c_sec_score"].to_numpy(np.float64), -20.0, 40.0)
    i3 = np.nan_to_num(x["d5_k_inst3_t1"].to_numpy(np.float64), nan=0.0)
    pol = np.clip(x["s1_pol_sc"].to_numpy(np.float64), 0.0, 10.0)
    kpl20 = x["d6_kpl_in20d_cnt"].to_numpy(np.float64)
    kpl_sec = np.clip(np.nan_to_num(x["d6_kpl_act_sec"].to_numpy(np.float64), nan=-10.0), -10.0, 12.0)
    is20 = x["d1_is_20cm"].to_numpy(np.float64)
    rfm = np.maximum(x["d1_real_fmv_yi"].to_numpy(np.float64), 1.0)
    us_sc = np.nan_to_num(x["s1_us_scis"].to_numpy(np.float64), nan=0.0)
    vpk = np.nan_to_num(x["d2_vol_ratio_pk"].to_numpy(np.float64), nan=0.5)
    lsh = np.clip(np.nan_to_num(x["d2_pull_lsh_mean"].to_numpy(np.float64), nan=0.2), 0.0, 0.8)
    r1 = x["d3_r1"].to_numpy(np.float64)
    amtr = np.nan_to_num(x["d1_amtr20"].to_numpy(np.float64), nan=1.0)
    p180 = np.nan_to_num(x["d2_pos180"].to_numpy(np.float64), nan=0.5)
    es = x["d3_early_seal_1000"].to_numpy(np.float64)

    extra = {
        "d10_s1_csec_x_real_lock": csec * (1.0 / (1.0 + rt / 10.0)) * nolh,
        "d10_s1_dd120_x_hr10_dry": dd120 * hr10 * (1.0 / (1.0 + rt / 8.0)),
        "d10_s1_pol_x_kpl20": np.log1p(pol) * np.clip(kpl20 / 4.0, 0.0, 1.5) * (1.0 + np.clip(kpl_sec / 12.0, -0.5, 1.0)),
        "d10_s1_20cm_x_wash_x_small": is20 * dd120 * (1.0 / (1.0 + rfm / 35.0)),
        "d10_s1_csec_x_lhb_clean": np.clip((csec - 10.0) / 15.0, 0.0, 2.0) * (1.0 + np.clip(x["d4_lhb_org_net_yi_5d"].to_numpy(np.float64) + x["d4_ths_cap_inflow_yi"].to_numpy(np.float64), -0.5, 1.5)) * nolh,
        "d10_s1_us_x_lowpos_x_dry": np.clip(us_sc, -0.2, 0.5) * (1.0 - p180) / (1.0 + rt / 10.0),
        "d10_s1_shrink_pull_x_ignite": np.clip(1.0 - abs(vpk - 0.55), 0.0, 1.0) * lsh * np.clip(r1 * 10.0, 0.0, 2.0),
        "d10_s1_kpl_dragon_x_pol": np.log1p(pol) * (1.0 + np.clip(x["d6_kpl_theme_dragon_r10"].to_numpy(np.float64), 0.0, 1.0)) * np.clip(x["d6_kpl_theme_dragon_hr10"].to_numpy(np.float64), 0.0, 1.0),
        "d10_s1_inst3_x_dd60_x_ir": np.clip(i3 + 0.5, 0.0, 1.8) * dd60 * (1.0 + 0.25 * np.minimum(x["d8_ir_survey_cnt_90d"].to_numpy(np.float64), 4.0)),
        "d10_s1_anti_exhaust_turn_lhasa": ((rt >= 25.0).astype(float) + (x["d4_lhb_lhasa_max_10d"].to_numpy(np.float64) >= 0.20).astype(float) + (x["d9_s5a_strict"].to_numpy(np.float64) > 0.5).astype(float)),
        "d10_s1_anti_high_climax": ((p180 >= 0.72) & (amtr >= 2.5)).astype(np.float64) * (1.0 + np.maximum(0.0, rt - 15.0) / 15.0),
        "d10_s1_anti_redline_chase": np.clip(0.30 - hr10, 0.0, 0.5) * (1.0 + rt / 20.0),
        "d10_s1_early_seal_x_csec": es * np.clip(csec / 14.0, 0.0, 2.0) * nolh,
        "d10_s1_rz_low_crowd_x_wash": dd120 * (1.0 / (1.0 + np.maximum(x["d8_rzyezb_pct"].to_numpy(np.float64), 0.0) / 3.0)),
    }
    specs = [
        {"factor": "d10_s1_csec_x_real_lock", "dim": "D10_s1_coev", "source_strategy": "E2", "desc": "两阶段板块先导*低真实换手锁仓*去拉萨"},
        {"factor": "d10_s1_dd120_x_hr10_dry", "dim": "D10_s1_coev", "source_strategy": "E2", "desc": "深跌出清*严重异动空间*低换手"},
        {"factor": "d10_s1_pol_x_kpl20", "dim": "D10_s1_coev", "source_strategy": "S3", "desc": "政策催化*KPL20日脉冲活跃题材"},
        {"factor": "d10_s1_20cm_x_wash_x_small", "dim": "D10_s1_coev", "source_strategy": "E3", "desc": "20cm弹性*低实流通市值*深洗"},
        {"factor": "d10_s1_csec_x_lhb_clean", "dim": "D10_s1_coev", "source_strategy": "E3", "desc": "两阶段板块强*干净龙虎榜机构游资净买"},
        {"factor": "d10_s1_us_x_lowpos_x_dry", "dim": "D10_s1_coev", "source_strategy": "S4", "desc": "美股剪刀差*低位*缩换手"},
        {"factor": "d10_s1_shrink_pull_x_ignite", "dim": "D10_s1_coev", "source_strategy": "E2", "desc": "缩量回踩下影承接*再点火"},
        {"factor": "d10_s1_kpl_dragon_x_pol", "dim": "D10_s1_coev", "source_strategy": "E3", "desc": "政策催化*KPL题材龙一趋势与空间"},
        {"factor": "d10_s1_inst3_x_dd60_x_ir", "dim": "D10_s1_coev", "source_strategy": "E2", "desc": "机构先导*60日回撤*机构调研密度"},
        {"factor": "d10_s1_anti_exhaust_turn_lhasa", "dim": "D10_s1_coev", "source_strategy": "E3", "desc": "反指:真实换手>=25%+拉萨接盘+老龙S5a综合雷"},
        {"factor": "d10_s1_anti_high_climax", "dim": "D10_s1_coev", "source_strategy": "E2", "desc": "反指:高位爆量滞涨/透支"},
        {"factor": "d10_s1_anti_redline_chase", "dim": "D10_s1_coev", "source_strategy": "E2", "desc": "反指:逼近严重异动红线高换手追高"},
        {"factor": "d10_s1_early_seal_x_csec", "dim": "D10_s1_coev", "source_strategy": "E3", "desc": "早盘封板抢筹*板块先导*去拉萨"},
        {"factor": "d10_s1_rz_low_crowd_x_wash", "dim": "D10_s1_coev", "source_strategy": "E2", "desc": "低融资拥挤*深洗出清"},
    ]
    df_e = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in extra.items()}, index=x.index)
    return pd.concat([x, df_e], axis=1), specs


def main() -> None:
    df_full, sh = br.load_single_track_assets("S1")
    df_iv = df_full[df_full["date"] <= br.VAL_END].copy().reset_index(drop=True)  # ZERO VAULT!
    df_iv, specs = add_s1_second_order_factors(df_iv)

    adf, info = br.compute_is_factor_atlas_and_slices(df_iv, specs, OUT_DIR / "factor_atlas_200plus.csv")
    print(f"[S1 Atlas] factors={info['n_factors']} decollinear={info['n_decollinear_kept']} n_is={info['n_is']} rss={br.rss_mb()}MB")
    print("IS slices base:", info["slices_base"])

    # Top positive, top anti-poison, top slice-flip
    pos = adf[(adf["is_anti_poison"] == 0) & (adf["ic_is"] > 0)].sort_values("ic_is", ascending=False).head(18)
    anti = adf[(adf["is_anti_poison"] == 1) | (adf["ic_is"] < -0.05)].sort_values("ic_is", ascending=True).head(18)
    flips = adf[adf["slice_flip"] == 1].sort_values("spread_pct", ascending=False).head(12)
    print("\n--- TOP POSITIVE (IS) ---")
    print(pos[["factor", "source_strategy", "ic_is", "spread_pct", "ic_2021", "ic_2022", "ic_2023", "decollinear_kept"]].to_string(index=False))
    print("\n--- TOP ANTI-INDICATOR / POISON (IS) ---")
    print(anti[["factor", "source_strategy", "ic_is", "spread_pct", "ic_2021", "ic_2022", "ic_2023", "ic_b10", "ic_b20"]].to_string(index=False))
    print("\n--- TOP STRUCTURAL SLICE FLIPS (IS) ---")
    print(flips[["factor", "source_strategy", "ic_is", "ic_bull", "ic_ice", "ic_b10", "ic_b20", "ic_mv_small", "ic_mv_midlg", "ic_sec_early", "ic_sec_crowd"]].to_string(index=False))

    # Check S1_ZF_Base thresholds in IS & VAL_EX924 (NO VAULT!)
    for thr in (105, 110, 115, 120):
        ev = br.eval_full_d15_suite(df_iv, sh, "score_zf_base", thr, 40, tie_col="s1_pol_sc", s1_cooldown=8, s1_upgrade=True, open_vault=False)
        print(f"ZF_Base thr={thr}: IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%,mdd={ev['IS']['mdd_pct']}%) | VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t,wr={ev['VAL_EX924']['win_rate_pct']}%)")

    # Inspect IS trades at ZF_Base >= 105 to diagnose losses/boundary cliff
    t_is, _ = br.simulate_single_slot(df_iv, sh, "score_zf_base", 105, 40, 30.0, "B", "s1_pol_sc", True, 8, True, br.IS_START, br.IS_END, br.IS_END)
    print("\n--- IS TRADES (ZF_Base >= 105) ---")
    if not t_is.empty:
        m_is = t_is.merge(df_iv[["date", "code", "d1_real_turn", "d2_hr10_pit", "d4_lhb_lhasa_max_10d", "d6_kpl_in20d_cnt", "d5_c_sec_rank", "d5_c_sec_score", "d9_s5a_strict"]], left_on=["signal_date", "code"], right_on=["date", "code"], how="left")
        print(m_is[["signal_date", "code", "sw2", "score", "ret", "d1_real_turn", "d2_hr10_pit", "d4_lhb_lhasa_max_10d", "d6_kpl_in20d_cnt"]].to_string(index=False))


if __name__ == "__main__":
    main()
