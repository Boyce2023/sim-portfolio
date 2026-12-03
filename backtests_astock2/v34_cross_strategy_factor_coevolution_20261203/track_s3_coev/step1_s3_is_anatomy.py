#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_s3_is_anatomy.py — Strictly IS (2021-2023) + VAL (<=2025-06-30) Diagnosis for 主升浪 (S3) Co-Evolution (ZERO VAULT)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_V34 = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_V34))

import v3_coev_factor_bridge as br  # noqa: E402


def add_s3_second_order_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    x = df.copy()
    n = len(x)
    g = lambda c, d=0.0: np.nan_to_num(x[c].to_numpy(np.float64), nan=d) if c in x.columns else np.full(n, d, np.float64)

    rt = g("d1_real_turn", 10.0)
    nolh = np.clip(1.0 - g("d4_lhb_lhasa_max_10d", 0.0), 0.0, 1.0)
    hr10 = np.clip(g("d2_hr10_pit", 0.6), 0.0, 1.2)
    hr30b = np.clip(g("d2_hr30_bench_pit", 1.5), 0.0, 3.0)
    vpk = np.clip(g("d2_vol_ratio_pk", 0.6), 0.0, 2.0)
    vc515 = np.clip(g("d2_vol_compress_5v15", 1.0), 0.1, 3.0)
    lsh = np.clip(g("d2_pull_lsh_mean", 0.2), 0.0, 0.8)
    wash = np.clip(g("d2_wash_bell", 0.0), 0.0, 2.0)
    eff = np.clip(g("d3_ret_per_turn_x_clv", 0.0), -0.1, 0.2)
    es = g("d3_early_seal_1000", 0.0)
    seal_r = np.clip(g("d3_seal_amt_ratio", 0.0), 0.0, 2.0)
    is20 = g("d1_is_20cm", 0.0)
    rfm = np.maximum(g("d1_real_fmv_yi", 40.0), 1.0)
    p180 = np.clip(g("d2_pos180", 0.5), 0.0, 1.0)
    amtr = np.clip(g("d1_amtr20", 1.0), 0.0, 6.0)
    kpl20 = np.clip(g("d6_kpl_in20d_cnt", 0.0), 0.0, 10.0)
    kpl_ins = np.clip(g("d6_kpl_act_inst_aw", -0.5), -1.0, 2.0)
    kpl_pure = np.clip(g("d6_kpl_purity_ratio", 0.0), 0.0, 1.0)
    kpl_add90 = np.clip(g("d6_kpl_first_add_90d", 0.0), 0.0, 3.0)
    dd120 = np.clip(-g("d5_sw2_dd120", -0.1), 0.0, 0.6)
    csec = np.clip(g("d5_c_sec_score", 0.0), -10.0, 40.0)
    i3 = np.clip(g("d5_k_inst3_t1", 0.0) + 0.5, 0.0, 1.8)
    lhb_net = np.clip(g("d4_lhb_org_net_yi_5d", 0.0) + g("d4_ths_cap_inflow_yi", 0.0), -0.5, 2.0)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0)
    surf = g("d4_lhb_oneday_surf_trap", 0.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0)
    s5a = g("d9_s5a_strict", 0.0)
    xq_sg = g("d8_xq_surge_5v60", 0.0)
    us60 = np.clip(g("d7_us_s4_scissor60", 0.0), -0.3, 0.8)

    extra = {
        "d10_s3_kpl20_x_micro_eff": (kpl20 / 4.0) * np.clip(kpl_ins + 0.4, 0.0, 1.8) * np.clip(eff * 50.0, 0.0, 2.0) * nolh,
        "d10_s3_wave2_shrink_wash": (1.0 / (1.0 + 2.0 * vpk)) * lsh * hr10 * (1.0 + wash),
        "d10_s3_shrink_compress_room": (1.0 / (0.3 + vc515)) * hr30b * (1.0 / (1.0 + rt / 10.0)),
        "d10_s3_sw2_dd_x_kpl_pure": dd120 * (0.4 + kpl_pure) * (1.0 + 0.4 * kpl_add90) * nolh,
        "d10_s3_20cm_early_seal_kpl": is20 * (0.3 + es + np.minimum(seal_r, 1.0)) * (1.0 / (1.0 + rfm / 40.0)) * np.clip(kpl20 / 3.0, 0.2, 1.5),
        "d10_s3_lhb_clean_x_inst3": lhb_net * i3 * nolh,
        "d10_s3_csec_x_hr10_lock": np.clip(csec / 15.0, 0.0, 2.0) * hr10 * (1.0 / (1.0 + rt / 10.0)),
        "d10_s3_us60_x_kpl_inst": np.maximum(us60, 0.0) * np.clip(kpl_ins + 0.5, 0.0, 1.8),
        "d10_s3_dragon_room_relay": np.clip(g("d6_kpl_theme_dragon_hr10", 0.5), 0.0, 1.0) * (1.0 + g("d6_kpl_theme_dragon_wave2", 0.0)) * hr10,
        "d10_s3_anti_lhasa_surf": (lhasa10 >= 0.12).astype(float) + (surf > 0.5).astype(float) + (rt >= 25.0).astype(float),
        "d10_s3_anti_redline_overext": np.clip(0.35 - hr10, 0.0, 0.5) + ((p180 >= 0.78) & (amtr >= 2.3)).astype(float),
        "d10_s3_anti_reg_s5a_euph": (reg30 >= 1.0).astype(float) + (s5a > 0.5).astype(float) + (xq_sg >= 2.5).astype(float),
    }
    specs = [
        {"factor": "d10_s3_kpl20_x_micro_eff", "dim": "D10_s3_coev", "source_strategy": "E3", "desc": "KPL20日脉冲机构先导*单位换手效率*去拉萨"},
        {"factor": "d10_s3_wave2_shrink_wash", "dim": "D10_s3_coev", "source_strategy": "E2", "desc": "缩量波峰*下影承接*严重异动空间*钟形洗盘"},
        {"factor": "d10_s3_shrink_compress_room", "dim": "D10_s3_coev", "source_strategy": "E2", "desc": "5v15量能压缩*30日异动空间*低真实换手"},
        {"factor": "d10_s3_sw2_dd_x_kpl_pure", "dim": "D10_s3_coev", "source_strategy": "S1", "desc": "申万二级深跌分层*KPL新增纯正概念*去拉萨"},
        {"factor": "d10_s3_20cm_early_seal_kpl", "dim": "D10_s3_coev", "source_strategy": "E3", "desc": "20cm早封板封单比*小实市值*KPL脉冲"},
        {"factor": "d10_s3_lhb_clean_x_inst3", "dim": "D10_s3_coev", "source_strategy": "E3", "desc": "干净龙虎榜机构游资净买*三层机构先导*去拉萨"},
        {"factor": "d10_s3_csec_x_hr10_lock", "dim": "D10_s3_coev", "source_strategy": "S1", "desc": "两阶段板块先导*异动空间*低换手锁仓"},
        {"factor": "d10_s3_us60_x_kpl_inst", "dim": "D10_s3_coev", "source_strategy": "S4", "desc": "美股60日剪刀差*KPL机构先导"},
        {"factor": "d10_s3_dragon_room_relay", "dim": "D10_s3_coev", "source_strategy": "E2", "desc": "KPL题材龙一异动空间与二波共振*个股异动空间"},
        {"factor": "d10_s3_anti_lhasa_surf", "dim": "D10_s3_coev", "source_strategy": "E3", "desc": "反指:拉萨>=12%+一日游陷阱+真实换手>=25%"},
        {"factor": "d10_s3_anti_redline_overext", "dim": "D10_s3_coev", "source_strategy": "E2", "desc": "反指:逼近严重异动红线+180日高位放量滞涨"},
        {"factor": "d10_s3_anti_reg_s5a_euph", "dim": "D10_s3_coev", "source_strategy": "S1", "desc": "反指:监管问询函+S5a老龙反包+雪球情绪暴涨"},
    ]
    df_e = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in extra.items()}, index=x.index)
    return pd.concat([x, df_e], axis=1), specs


def main() -> None:
    df_full, sh = br.load_single_track_assets("S3")
    df_iv = df_full[df_full["date"] <= br.VAL_END].copy().reset_index(drop=True)  # ZERO VAULT!
    df_iv, specs = add_s3_second_order_factors(df_iv)

    adf, info = br.compute_is_factor_atlas_and_slices(df_iv, specs, OUT_DIR / "factor_atlas_200plus.csv")
    print(f"[S3 Atlas] factors={info['n_factors']} decollinear={info['n_decollinear_kept']} n_is={info['n_is']} rss={br.rss_mb()}MB")
    print("IS slices base:", info["slices_base"])

    pos = adf[(adf["is_anti_poison"] == 0) & (adf["ic_is"] > 0)].sort_values("ic_is", ascending=False).head(20)
    anti = adf[(adf["is_anti_poison"] == 1) | (adf["ic_is"] < -0.025)].sort_values("ic_is", ascending=True).head(20)
    flips = adf[adf["slice_flip"] == 1].sort_values("spread_pct", ascending=False).head(15)
    print("\n--- TOP POSITIVE (IS) ---")
    print(pos[["factor", "source_strategy", "ic_is", "spread_pct", "ic_2021", "ic_2022", "ic_2023", "decollinear_kept"]].to_string(index=False))
    print("\n--- TOP ANTI-INDICATOR / POISON (IS) ---")
    print(anti[["factor", "source_strategy", "ic_is", "spread_pct", "ic_2021", "ic_2022", "ic_2023", "ic_b10", "ic_b20"]].to_string(index=False))
    print("\n--- TOP STRUCTURAL SLICE FLIPS (IS) ---")
    print(flips[["factor", "source_strategy", "ic_is", "ic_bull", "ic_ice", "ic_b10", "ic_b20", "ic_mv_small", "ic_mv_midlg", "ic_sec_early", "ic_sec_crowd"]].to_string(index=False))

    print("\n--- S3 Baselines (IS & VAL_EX924, NO VAULT!) ---")
    for sc_col, thr, lbl in [("score_zf_base", 118.0, "S3_ZF_Base(118)"), ("score_theme_secin20_zf", 118.0, "S3_Theme_SecIn20_ZF(118)"), ("score_theme_secin20_zf", 114.0, "S3_Theme_SecIn20_ZF(114)")]:
        ev = br.eval_full_d15_suite(df_iv, sh, sc_col, thr, 10, tie_col="d2_brk180", open_vault=False)
        print(f"{lbl:26s}: IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%,mdd={ev['IS']['mdd_pct']}%) | 21={ev['IS_2021']['mult']}x 22={ev['IS_2022']['mult']}x 23={ev['IS_2023']['mult']}x | VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t)")

    ref = br.load_v33_prod_reference(sh)
    print("S3_Prod_Ref (IS/VAL):", {k: ref.get("S3_Prod", {}).get(k) for k in ("IS", "VAL_EX924")})
    print("S3_Theme_SecIn20_Ref (IS/VAL):", {k: ref.get("S3_Theme_SecIn20", {}).get(k) for k in ("IS", "VAL_EX924")})


if __name__ == "__main__":
    main()
