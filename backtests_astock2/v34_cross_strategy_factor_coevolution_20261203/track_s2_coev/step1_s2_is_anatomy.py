#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_s2_is_anatomy.py — Strictly IS (2021-2023) + VAL (<=2025-06-30) Diagnosis for 轮动 (S2) Co-Evolution (ZERO VAULT)."""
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


def add_s2_second_order_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    x = df.copy()
    n = len(x)
    g = lambda c, d=0.0: np.nan_to_num(x[c].to_numpy(np.float64), nan=d) if c in x.columns else np.full(n, d, np.float64)

    rt = g("d1_real_turn", 10.0)
    nolh = np.clip(1.0 - g("d4_lhb_lhasa_max_10d", 0.0), 0.0, 1.0)
    hr10 = np.clip(g("d2_hr10_pit", 0.6), 0.0, 1.2)
    hr30b = np.clip(g("d2_hr30_bench_pit", 1.5), 0.0, 3.0)
    sw2_rk = np.clip(g("d5_sw2_d20_rk", 0.5), 0.0, 1.0)
    amp_r = np.clip(g("d2_amp_ratio", 1.0), 0.0, 3.5)
    zt20 = np.clip(g("d3_zt_cnt_20d", 0.0), 0.0, 10.0)
    eff = np.clip(g("d3_ret_per_turn_x_clv", 0.0), -0.1, 0.2)
    vpk = np.clip(g("d2_vol_ratio_pk", 0.6), 0.0, 2.0)
    lsh = np.clip(g("d2_pull_lsh_mean", 0.2), 0.0, 0.8)
    is20 = g("d1_is_20cm", 0.0)
    rfm = np.maximum(g("d1_real_fmv_yi", 40.0), 1.0)
    p180 = np.clip(g("d2_pos180", 0.5), 0.0, 1.0)
    amtr = np.clip(g("d1_amtr20", 1.0), 0.0, 6.0)
    upsh1 = np.clip(g("d2_upsh1", 0.2), 0.0, 1.0)
    lhb_net = np.clip(g("d4_lhb_org_net_yi_5d", 0.0) + g("d4_ths_cap_inflow_yi", 0.0), -0.5, 2.0)
    i3 = np.clip(g("d5_k_inst3_t1", 0.0) + 0.5, 0.0, 1.8)
    gold = g("d5_k_gold_20d_t1", 0.0)
    us20 = np.clip(g("d7_us_s4_scissor20", 0.0), -0.3, 0.6)
    kpl_add90 = np.clip(g("d6_kpl_first_add_90d", 0.0), 0.0, 3.0)
    kpl_pure = np.clip(g("d6_kpl_purity_ratio", 0.0), 0.0, 1.0)
    kpl_in5 = np.clip(g("d6_kpl_in5d_cnt", 0.0), 0.0, 5.0)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0)
    surf = g("d4_lhb_oneday_surf_trap", 0.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0)
    bad30 = g("d8_bad_notice_30d_cnt", 0.0)
    s5a = g("d9_s5a_strict", 0.0)

    extra = {
        "d10_s2_stealth_inflect": g("d5_sw2_bottom_inflect", 0.0) * (1.1 - sw2_rk) * (1.0 / (1.0 + rt / 8.0)) * nolh,
        "d10_s2_darkhorse_room_wake": (1.05 - sw2_rk) * amp_r * hr10 * nolh,
        "d10_s2_calm_lock_eff": (1.0 / (1.0 + zt20)) * (1.0 / (1.0 + rt / 10.0)) * np.clip(eff * 50.0, -0.5, 2.5),
        "d10_s2_early_lhb_clean": lhb_net * nolh * (1.1 - sw2_rk),
        "d10_s2_shrink_pull_wake": (1.0 / (1.0 + 2.0 * vpk)) * lsh * amp_r * hr30b,
        "d10_s2_20cm_small_darkhorse": is20 * (1.0 / (1.0 + rfm / 35.0)) * (1.0 / (1.0 + zt20)) * (1.0 / (1.0 + rt / 12.0)),
        "d10_s2_kpl_fresh_concept": kpl_add90 * kpl_pure * (1.0 / (1.0 + rt / 12.0)),
        "d10_s2_inst3_gold_early": i3 * (1.0 + gold) * (1.1 - sw2_rk),
        "d10_s2_us_scissor_early": np.maximum(us20, 0.0) * (1.05 - p180) * (1.0 / (1.0 + rt / 10.0)),
        "d10_s2_anti_crowd_hot_sec": np.clip(sw2_rk - 0.72, 0.0, 0.30) * (1.0 + kpl_in5),
        "d10_s2_anti_lhasa_exhaust": ((rt >= 22.0).astype(float) + (lhasa10 >= 0.15).astype(float) + (surf > 0.5).astype(float)),
        "d10_s2_anti_redline_zt_crowd": np.clip(0.42 - hr10, 0.0, 0.5) + np.clip(zt20 - 2.0, 0.0, 4.0) * 0.25,
        "d10_s2_anti_high_climax_ush": ((p180 >= 0.78) & (amtr >= 2.2)).astype(float) + np.clip(upsh1 - 0.35, 0.0, 0.65),
        "d10_s2_anti_reg_bad_s5a": ((reg30 >= 1.0).astype(float) + (bad30 >= 1.0).astype(float) + (s5a > 0.5).astype(float)),
    }
    specs = [
        {"factor": "d10_s2_stealth_inflect", "dim": "D10_s2_coev", "source_strategy": "S1", "desc": "板块底部深跌拐点*非拥挤分位*低真实换手*去拉萨"},
        {"factor": "d10_s2_darkhorse_room_wake", "dim": "D10_s2_coev", "source_strategy": "E2", "desc": "非拥挤暗马板块*振幅唤醒*异动空间*去拉萨"},
        {"factor": "d10_s2_calm_lock_eff", "dim": "D10_s2_coev", "source_strategy": "E3", "desc": "低20日涨停拥挤*低真实换手*单位换手效率"},
        {"factor": "d10_s2_early_lhb_clean", "dim": "D10_s2_coev", "source_strategy": "E3", "desc": "干净龙虎榜机构游资净买*去拉萨*非拥挤板块"},
        {"factor": "d10_s2_shrink_pull_wake", "dim": "D10_s2_coev", "source_strategy": "E2", "desc": "缩量波峰回调*下影承接*再唤醒*30日异动空间"},
        {"factor": "d10_s2_20cm_small_darkhorse", "dim": "D10_s2_coev", "source_strategy": "E3", "desc": "20cm*小实流通市值*低涨停拥挤*低换手"},
        {"factor": "d10_s2_kpl_fresh_concept", "dim": "D10_s2_coev", "source_strategy": "E3", "desc": "近90日KPL新增概念*高纯度*低换手"},
        {"factor": "d10_s2_inst3_gold_early", "dim": "D10_s2_coev", "source_strategy": "S1", "desc": "三层机构先导*早期黄金坑*非拥挤板块"},
        {"factor": "d10_s2_us_scissor_early", "dim": "D10_s2_coev", "source_strategy": "S4", "desc": "美股20日剪刀差*低位*低换手"},
        {"factor": "d10_s2_anti_crowd_hot_sec", "dim": "D10_s2_coev", "source_strategy": "S3", "desc": "反指:板块高度拥挤(>72%分位)*KPL高频热榜(防追高杀暗马)"},
        {"factor": "d10_s2_anti_lhasa_exhaust", "dim": "D10_s2_coev", "source_strategy": "E3", "desc": "反指:真实换手>=22%+拉萨>=15%+一日游陷阱"},
        {"factor": "d10_s2_anti_redline_zt_crowd", "dim": "D10_s2_coev", "source_strategy": "E2", "desc": "反指:逼近严重异动红线+20日多板拥挤"},
        {"factor": "d10_s2_anti_high_climax_ush", "dim": "D10_s2_coev", "source_strategy": "E2", "desc": "反指:180日高位放量滞涨+长上影出货"},
        {"factor": "d10_s2_anti_reg_bad_s5a", "dim": "D10_s2_coev", "source_strategy": "E3", "desc": "反指:监管函/负面减持公告/S5a老龙陷阱"},
    ]
    df_e = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in extra.items()}, index=x.index)
    return pd.concat([x, df_e], axis=1), specs


def main() -> None:
    df_full, sh = br.load_single_track_assets("S2")
    df_iv = df_full[df_full["date"] <= br.VAL_END].copy().reset_index(drop=True)  # ZERO VAULT!
    df_iv, specs = add_s2_second_order_factors(df_iv)

    adf, info = br.compute_is_factor_atlas_and_slices(df_iv, specs, OUT_DIR / "factor_atlas_200plus.csv")
    print(f"[S2 Atlas] factors={info['n_factors']} decollinear={info['n_decollinear_kept']} n_is={info['n_is']} rss={br.rss_mb()}MB")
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

    print("\n--- S2_ZF_Base Baseline (IS & VAL_EX924, NO VAULT!) ---")
    for thr in (75, 79, 81, 83, 85, 87):
        ev = br.eval_full_d15_suite(df_iv, sh, "score_zf_base", thr, 10, tie_col="s2_tie_orig", open_vault=False)
        print(f"S2_ZF_Base(thr={thr}): IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%,mdd={ev['IS']['mdd_pct']}%) | 21={ev['IS_2021']['mult']}x 22={ev['IS_2022']['mult']}x 23={ev['IS_2023']['mult']}x | VAL_RAW={ev['VAL_RAW']['mult']}x VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t)")

    ref = br.load_v33_prod_reference(sh).get("S2_Prod", {})
    print("S2_Prod_Ref (IS & VAL_EX924 only):", {k: ref.get(k) for k in ("IS", "VAL_RAW", "VAL_EX924")})


if __name__ == "__main__":
    main()
