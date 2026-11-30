#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_v21_ablation.py
Strictly 2021-2024 ONLY (CACHE_NF_TRUNC <= 2024-12-31) step-by-step ablation &
bonus concept-PIT hypothesis verification. Zero 2025-2026 data access.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import s3_v2_data as s3d
import s3_v21_data as d21
import s3_v21_engine as eng

TUNE_START = "2021-01-04"
TUNE_END = "2024-12-31"


def _build_concept_bonus_mat(env: d21.S3V21Env, mode: str) -> np.ndarray:
    """Strictly causal <= 2024-12-31 concept bonus matrix (+4 if recent clean PIT tag <= 60d)."""
    junk = {"其他", "ST板块", "次新股", "业绩增长", "业绩预增", "股权转让", "高送转", "并购重组", "再融资", "资产管理", "超跌", "行业龙头"}
    df = pd.read_parquet(s3d.DATA_DIR / "a_concept_business_pit.parquet")
    types = ["IR_REPORT_CONCEPT_MENTION_PIT"] if mode == "IR60" else ["KPL_CONCEPT_FIRST_ADD_PIT", "IR_REPORT_CONCEPT_MENTION_PIT"]
    df = df[df["record_type"].isin(types) & (df["pit_avail_date"] <= TUNE_END) & (~df["item_name"].isin(junk))].copy()
    c6_to_j = {str(c).zfill(6): j for j, c in enumerate(env.codes)}
    hit = np.zeros((env.T, env.N), dtype=bool)
    for r in df.itertuples(index=False):
        j = c6_to_j.get(str(r.code).zfill(6), -1)
        if j < 0:
            continue
        ti = int(np.searchsorted(env.dates, str(r.pit_avail_date)[:10], side="left"))
        if ti < env.T:
            hit[ti, j] = True
    cur = np.full(env.N, -9999, dtype=np.int32)
    out = np.zeros((env.T, env.N), dtype=np.int8)
    for t in range(env.T):
        cur[hit[t]] = t
        out[t] = np.where((t - cur) <= 60, 4, 0).astype(np.int8)
    return out


def run_2021_2024_ablation() -> tuple[pd.DataFrame, dict]:
    """Run all V2 -> V2.1 ablations strictly on truncated 2024-12-31 environment."""
    t_dir = Path("/tmp/s3_v21_abl_trunc_20241231")
    s3_ex = s3d.ensure_s3_extra_cache(s3d.CACHE_NF_TRUNC, t_dir, TUNE_END)
    env = d21.S3V21Env(s3d.CACHE_NF_TRUNC, s3_ex, TUNE_END)
    pit_names = s3d.load_pit_names(TUNE_END)
    c3 = env.c3_ret

    cb_ir60 = _build_concept_bonus_mat(env, "IR60")
    cb_any60 = _build_concept_bonus_mat(env, "ANY60")

    base_v2 = dict(thr=90, sector_mode="V2", r9_mode="V2", r10_cap=-999, r11_mode="V2", el20_pts=0, min_dl=120, be_trig=None)
    v21_locked = dict(thr=100, sector_mode="SW2_OR_SW3_FAST", r9_mode="INST_CAP8", r10_cap=-16, r11_mode="NONE", el20_pts=4, min_dl=60, be_trig=0.15)

    specs = [
        ("00_V2_BASELINE", base_v2),
        ("01_STEP1_R9_INST_CAP8", {**base_v2, "r9_mode": "INST_CAP8"}),
        ("02_STEP2_R11_NONE_R10CAP16", {**base_v2, "r9_mode": "INST_CAP8", "r11_mode": "NONE", "r10_cap": -16}),
        ("03_STEP3_SW2_SW3_FAST_DL60", {**base_v2, "r9_mode": "INST_CAP8", "r11_mode": "NONE", "r10_cap": -16, "sector_mode": "SW2_OR_SW3_FAST", "min_dl": 60}),
        ("04_STEP4_20CM_EL4_T100", {**v21_locked, "be_trig": None}),
        ("05_STEP5_V21_LOCKED_BE15", v21_locked),
        ("06_ABL_BE18_GUARD", {**v21_locked, "be_trig": 0.18}),
        ("07_ABL_BEAR_ENTRY_ONLY", {**v21_locked, "bear_exit": "entry_only"}),
        ("08_ABL_BEAR_FORCE_WEAK", {**v21_locked, "bear_exit": "force_if_weak"}),
        ("09_ABL_G1C_TRI_IDX", {**v21_locked, "bear_mode": "G1C"}),
        ("10_ABL_CONCEPT_IR60_PLUS4", {**v21_locked, "concept_bonus_mat": cb_ir60}),
        ("11_ABL_CONCEPT_ANY60_PLUS4", {**v21_locked, "concept_bonus_mat": cb_any60}),
        ("12_PLATEAU_T96", {**v21_locked, "thr": 96}),
        ("13_PLATEAU_T98", {**v21_locked, "thr": 98}),
        ("14_PLATEAU_T100", v21_locked),
        ("15_PLATEAU_T102", {**v21_locked, "thr": 102}),
        ("16_PLATEAU_T104", {**v21_locked, "thr": 104}),
    ]

    rows = []
    out_map = {}
    for lbl, kw in specs:
        tr_df, nav_r, _ = eng.simulate_v21(env, pit_names, TUNE_START, TUNE_END, 30, **kw)
        st = eng.window_stats(tr_df, nav_r, c3, env.dates, TUNE_START, TUNE_END, 30)
        rec = {
            "config": lbl,
            "n_trades": st["n_trades"],
            "win_rate_pct": st["win_rate_pct"],
            "profit_loss_ratio": st["profit_loss_ratio"],
            "ret_pct": st["ret_pct"],
            "excess_pct": st["excess_pct"],
            "mdd_pct": st["mdd_pct"],
            "true_dragon_hit_rate_pct": st["true_dragon_hit_rate_pct"],
            "mfe40_ge40_pct": st["mfe40_ge40_pct"],
            "mfe60_ge40_pct": st["mfe60_ge40_pct"],
            "mfe60_ge40_vol2x_pct": st["mfe60_ge40_vol2x_pct"],
            "mfe40_ge20_pct": st["mfe40_ge20_pct"],
            "flop20_lt5_pct": st["flop20_lt5_pct"],
            "med_mfe40_pct": st["med_mfe40_pct"],
            "med_mfe60_pct": st["med_mfe60_pct"],
            "med_vol_x_60": st["med_vol_x_60"],
        }
        rows.append(rec)
        out_map[lbl] = rec

    env.close()
    shutil.rmtree(t_dir, ignore_errors=True)
    return pd.DataFrame(rows), out_map
