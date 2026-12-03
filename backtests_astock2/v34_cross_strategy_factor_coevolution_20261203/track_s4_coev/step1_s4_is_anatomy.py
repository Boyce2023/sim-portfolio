#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_s4_is_anatomy.py — Strictly IS (2021-2023) + VAL (<=2025-06-30) Diagnosis for 美股映射 (S4) Co-Evolution (ZERO VAULT)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_V34 = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_V34))

import v3_coev_factor_bridge as br  # noqa: E402


def add_s4_second_order_factors(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    x = df.copy()
    n = len(x)
    g = lambda c, d=0.0: np.nan_to_num(x[c].to_numpy(np.float64), nan=d) if c in x.columns else np.full(n, d, np.float64)

    rt = g("d1_real_turn", 10.0)
    nolh = np.clip(1.0 - g("d4_lhb_lhasa_max_10d", 0.0), 0.0, 1.0)
    hr10 = np.clip(g("d2_hr10_pit", 0.6), 0.0, 1.2)
    vpk = np.clip(g("d2_vol_ratio_pk", 0.6), 0.0, 2.0)
    is20 = g("d1_is_20cm", 0.0)
    rfm = np.maximum(g("d1_real_fmv_yi", 40.0), 1.0)
    p180 = np.clip(g("d2_pos180", 0.5), 0.0, 1.0)
    amtr = np.clip(g("d1_amtr20", 1.0), 0.0, 6.0)
    sc20 = g("s4_scis20", 0.0); sc60 = g("s4_scis60", 0.0)
    usr20 = g("s4_us_r20", 0.0); usex20 = g("s4_us_ex20", 0.0)
    kpl_pure = np.clip(g("d6_kpl_purity_ratio", 0.0), 0.0, 1.0)
    kpl_add90 = np.clip(g("d6_kpl_first_add_90d", 0.0), 0.0, 3.0)
    kpl_app = g("d6_kpl_appear_days", 0.0)
    i3 = np.clip(g("d5_k_inst3_t1", 0.0) + 0.5, 0.0, 1.8)
    strk = np.clip(g("d5_k_strk_t1", 0.0), 0.0, 10.0)
    csec = np.clip(g("d5_c_sec_score", 0.0), -10.0, 40.0)
    pol = np.clip(g("d7_pol_sc", 0.0), 0.0, 8.0)
    lhb_net = np.clip(g("d4_lhb_org_net_yi_5d", 0.0) + g("d4_ths_cap_inflow_yi", 0.0), -0.5, 2.0)
    lhasa10 = g("d4_lhb_lhasa_max_10d", 0.0)
    surf = g("d4_lhb_oneday_surf_trap", 0.0)
    reg30 = g("d8_reg_notice_30d_cnt", 0.0)
    den30 = g("d8_ir_denial_cnt_30d", 0.0)
    pos30 = g("d8_ir_pos_cnt_30d", 0.0)
    sv90 = g("d8_ir_survey_cnt_90d", 0.0)

    extra = {
        "d10_s4_us60_x_kpl_pure": np.clip(sc60, 0.0, 1.0) * (0.4 + kpl_pure) * (1.0 + 0.4 * kpl_add90),
        "d10_s4_us20_x_3layer_heat": np.clip(sc20, 0.0, 0.8) * i3 * (1.0 + 0.2 * np.minimum(strk, 5.0)),
        "d10_s4_us_x_lhb_clean": np.clip(usex20, -0.1, 0.5) * (1.0 + lhb_net) * nolh,
        "d10_s4_us_x_shrink_room": np.clip(sc60, 0.0, 0.8) * hr10 * (1.0 / (1.0 + 1.5 * vpk)) * (1.0 / (1.0 + rt / 10.0)),
        "d10_s4_us_x_20cm_small_el": is20 * (1.0 / (1.0 + rfm / 45.0)) * np.maximum(usr20, 0.0) * nolh,
        "d10_s4_us_x_ir_pos_survey": np.maximum(sc60, 0.0) * (1.0 + 0.25 * np.minimum(sv90, 4.0)) * (1.0 + 0.25 * np.minimum(pos30, 3.0)),
        "d10_s4_us_x_csec_pol": np.maximum(usr20, 0.0) * np.clip(csec / 15.0, 0.0, 2.0) * (1.0 + 0.15 * pol),
        "d10_s4_anti_lhasa_exhaust": (rt >= 22.0).astype(float) + (lhasa10 >= 0.12).astype(float) + (surf > 0.5).astype(float),
        "d10_s4_anti_fake_denial": (den30 >= 1.0).astype(float) + ((kpl_pure < 0.20) & (kpl_app < 2.0)).astype(float),
        "d10_s4_anti_overextended_a": np.clip(0.35 - hr10, 0.0, 0.5) + ((p180 >= 0.78) & (amtr >= 2.2)).astype(float) + (reg30 >= 1.0).astype(float),
    }
    specs = [
        {"factor": "d10_s4_us60_x_kpl_pure", "dim": "D10_s4_coev", "source_strategy": "E3", "desc": "美股60日剪刀差*KPL概念纯正度*近90日新增正宗概念"},
        {"factor": "d10_s4_us20_x_3layer_heat", "dim": "D10_s4_coev", "source_strategy": "S3", "desc": "美股20日剪刀差*申万三层机构先导与连榜热度"},
        {"factor": "d10_s4_us_x_lhb_clean", "dim": "D10_s4_coev", "source_strategy": "E3", "desc": "美股相对SPY超额*干净龙虎榜机构游资净买*去拉萨"},
        {"factor": "d10_s4_us_x_shrink_room", "dim": "D10_s4_coev", "source_strategy": "E2", "desc": "美股60日剪刀差*严重异动空间*缩量锁仓*低真实换手"},
        {"factor": "d10_s4_us_x_20cm_small_el", "dim": "D10_s4_coev", "source_strategy": "E3", "desc": "20cm*小实流通市值*美股涨势*去拉萨"},
        {"factor": "d10_s4_us_x_ir_pos_survey", "dim": "D10_s4_coev", "source_strategy": "E3", "desc": "美股60日剪刀差*互动易去否认积极回复*机构调研密度"},
        {"factor": "d10_s4_us_x_csec_pol", "dim": "D10_s4_coev", "source_strategy": "S1", "desc": "美股映射*政策两阶段板块先导与催化"},
        {"factor": "d10_s4_anti_lhasa_exhaust", "dim": "D10_s4_coev", "source_strategy": "E3", "desc": "反指:A股端真实换手>=22%+拉萨>=12%+一日游接盘"},
        {"factor": "d10_s4_anti_fake_denial", "dim": "D10_s4_coev", "source_strategy": "E3", "desc": "反指:互动易公开否认暂无合作或伪概念低纯度"},
        {"factor": "d10_s4_anti_overextended_a", "dim": "D10_s4_coev", "source_strategy": "E2", "desc": "反指:A股已逼近异动红线/高位爆量透支/监管函"},
    ]
    df_e = pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in extra.items()}, index=x.index)
    return pd.concat([x, df_e], axis=1), specs


def main() -> None:
    df_full, sh = br.load_single_track_assets("S4")
    df_iv = df_full[df_full["date"] <= br.VAL_END].copy().reset_index(drop=True)  # ZERO VAULT!
    df_iv, specs = add_s4_second_order_factors(df_iv)

    adf, info = br.compute_is_factor_atlas_and_slices(df_iv, specs, OUT_DIR / "factor_atlas_200plus.csv")
    print(f"[S4 Atlas] factors={info['n_factors']} decollinear={info['n_decollinear_kept']} n_is={info['n_is']} rss={br.rss_mb()}MB")
    print("IS slices base:", info["slices_base"])

    pos = adf[(adf["is_anti_poison"] == 0) & (adf["ic_is"] > 0)].sort_values("ic_is", ascending=False).head(20)
    anti = adf[(adf["is_anti_poison"] == 1) | (adf["ic_is"] < -0.025)].sort_values("ic_is", ascending=True).head(20)
    flips = adf[adf["slice_flip"] == 1].sort_values("spread_pct", ascending=False).head(12)
    print("\n--- TOP POSITIVE (IS) ---")
    print(pos[["factor", "source_strategy", "ic_is", "spread_pct", "ic_2021", "ic_2022", "ic_2023", "decollinear_kept"]].to_string(index=False))
    print("\n--- TOP ANTI-INDICATOR / POISON (IS) ---")
    print(anti[["factor", "source_strategy", "ic_is", "spread_pct", "ic_2021", "ic_2022", "ic_2023", "ic_b10", "ic_b20"]].to_string(index=False))
    print("\n--- TOP STRUCTURAL SLICE FLIPS (IS) ---")
    print(flips[["factor", "source_strategy", "ic_is", "ic_bull", "ic_ice", "ic_b10", "ic_b20", "ic_mv_small", "ic_mv_midlg", "ic_sec_early", "ic_sec_crowd"]].to_string(index=False))

    print("\n--- S4_ZF_Base Baselines (IS & VAL_EX924, NO VAULT!) ---")
    m_st = df_iv["s4_strict_gate"].to_numpy(int) == 1
    for lbl, flt, thrs in [("S4_StrictGate", m_st, (90, 95, 100, 105, 110)), ("S4_WidePool", None, (105, 110, 114, 118))]:
        for t in thrs:
            ev = br.eval_full_d15_suite(df_iv, sh, "score_zf_base", float(t), 20, tie_col=None, open_vault=False, extra_filter=flt)
            print(f"{lbl}({t}): IS={ev['IS']['mult']}x({ev['IS']['n_trades']}t,wr={ev['IS']['win_rate_pct']}%) | VAL_EX924={ev['VAL_EX924']['mult']}x({ev['VAL_EX924']['n_trades']}t)")
    ref = br.load_v33_prod_reference(sh).get("S4_Prod", {})
    print("S4_Prod_Ref (IS/VAL):", {k: ref.get(k) for k in ("IS", "VAL_RAW", "VAL_EX924")})


if __name__ == "__main__":
    main()
