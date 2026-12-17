#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w9_dir_a_lib.py — Direction A pre-ZT positive reverse-bonus rules & single-strategy evaluators."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from _w9_common import WINDOWS_5Y
from _w9_eval_lib import compute_mtm_single, eval_pulled_in_cohort, pick_strategy_slot


def get_bonus_scales(sid: str) -> list[float]:
    if sid == "s_1to2":
        return [15.0, 25.0, 35.0]
    if sid in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        return [3.0, 5.0, 8.0]
    return [5.0, 8.0, 12.0]  # 100-pt scale (2to3, 3to4, 4to5, high)


def get_dir_a_rules() -> list[tuple[str, str, Callable[[pd.DataFrame], np.ndarray], list[str] | None]]:
    """Return (rule_id, desc, mask_fn, target_sids_or_None_for_all8)."""
    return [
        (
            "A1_pre10_zt_pullback",
            "前10日有涨停且板后回落洗盘(zt_cnt_pre10>=1 & post_zt_cum_ret_10d<=0%)",
            lambda d: (d["zt_cnt_pre10"].fillna(0).to_numpy(float) >= 1) & (d["post_zt_cum_ret_10d"].fillna(9.0).to_numpy(float) <= 0.0),
            None,
        ),
        (
            "A1_pre20_zt_pullback",
            "前20日有涨停且板后回落洗盘(zt_cnt_pre20>=1 & post_zt_cum_ret_20d<=0%)",
            lambda d: (d["zt_cnt_pre20"].fillna(0).to_numpy(float) >= 1) & (d["post_zt_cum_ret_20d"].fillna(9.0).to_numpy(float) <= 0.0),
            None,
        ),
        (
            "A1_pre20_zt_deep_wash",
            "前20日有涨停且板后深洗(zt_cnt_pre20>=1 & post_zt_cum_ret_20d<=-5%)",
            lambda d: (d["zt_cnt_pre20"].fillna(0).to_numpy(float) >= 1) & (d["post_zt_cum_ret_20d"].fillna(9.0).to_numpy(float) <= -0.05),
            None,
        ),
        (
            "A2_clean_low_mod",
            "纯净低位/横盘启动(zt_cnt_pre20==0 & ret_pre20 in [-15%, +10%])",
            lambda d: (d["zt_cnt_pre20"].fillna(9).to_numpy(float) == 0) & d["ret_pre20"].between(-0.15, 0.10, inclusive="both").fillna(False).to_numpy(bool),
            None,
        ),
        (
            "A2_near_high_clean",
            "近高点洁净启动(dd20_hl>-10% & zt_cnt_pre20==0)",
            lambda d: (d["dd20_hl"].fillna(-9.0).to_numpy(float) > -0.10) & (d["zt_cnt_pre20"].fillna(9).to_numpy(float) == 0),
            None,
        ),
        (
            "A2_gold_dip_25_18",
            "黄金洗盘带(dd20_hl in [-25%, -18%])",
            lambda d: d["dd20_hl"].between(-0.25, -0.18, inclusive="both").fillna(False).to_numpy(bool),
            None,
        ),
        (
            "A2_prewave_strong_15",
            "前波走强启动(ret_pre20>=15%)",
            lambda d: d["ret_pre20"].fillna(-9.0).to_numpy(float) >= 0.15,
            None,
        ),
    ]


def eval_one_dir_a_rule(
    df_sid: pd.DataFrame,
    sid: str,
    rule_id: str,
    desc: str,
    mask: np.ndarray,
    bonus: float,
    score_col: str,
    base_pk_m: dict[str, dict[str, Any]],
    base_pk_keys: dict[str, set[tuple[str, str]]],
    cal: list[str],
    c300: np.ndarray,
    mode: str = "pull_and_rerank",
) -> dict[str, Any]:
    """Evaluate a positive bonus rule on near-threshold pulls + single-strategy slot MTM."""
    g_ok = df_sid["gates_active"].to_numpy(bool)
    sc0 = df_sid[score_col].to_numpy(float)
    thr = df_sid["thr"].to_numpy(float)
    mg0 = sc0 - thr

    if mode == "rerank_only":
        pass_m = g_ok & (mg0 >= 0.0)
        sc_new = np.where(pass_m & mask, sc0 + bonus, sc0)
        pulled_df = df_sid.iloc[0:0].copy()
    else:
        sc_new = np.where(g_ok & mask, sc0 + bonus, sc0)
        pass_m = g_ok & ((sc_new - thr) >= 0.0)
        pulled_m = g_ok & (mg0 < 0.0) & ((sc_new - thr) >= 0.0)
        pulled_df = df_sid.loc[pulled_m].copy()

    near_all = df_sid.loc[g_ok & (mg0 < 0.0) & (mg0 >= -max(25.0, bonus * 1.5))].copy()
    pull_stats = eval_pulled_in_cohort(pulled_df, near_all)

    sub = df_sid.loc[pass_m].copy()
    sub["_sc_new"] = sc_new[pass_m]
    pk = pick_strategy_slot(sub, sid, use_score_col="_sc_new")
    pk_m = compute_mtm_single(pk, cal, c300, WINDOWS_5Y)

    # Compute diff trades vs base_pk
    out_row: dict[str, Any] = {
        "base_type": "F_Joint" if score_col == "score_oh3" else "P0",
        "mode": mode, "sid": sid, "rule_id": rule_id, "desc": desc, "bonus": float(bonus),
        "cand_hit_n": int((g_ok & mask).sum()),
        "pulled_total_n": int(len(pulled_df)),
    }
    for wn, _, _ in WINDOWS_5Y:
        ps = pull_stats[wn]
        bm, vm = base_pk_m[wn], pk_m[wn]
        st = pk[(pk["buy_date"] >= WINDOWS_5Y[[x[0] for x in WINDOWS_5Y].index(wn)][1]) & (pk["buy_date"] <= WINDOWS_5Y[[x[0] for x in WINDOWS_5Y].index(wn)][2])] if not pk.empty else pk
        vk = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): float(r.net_ret_120) for r in st.itertuples(index=False)} if not st.empty else {}
        bk = base_pk_keys[wn]
        add_n = sum(1 for k in vk if k not in bk)
        drop_n = sum(1 for k in bk if k not in vk)
        out_row[f"pull_{wn}_n"] = ps["n"]
        out_row[f"pull_{wn}_wr120"] = ps["wr120%"]
        out_row[f"pull_{wn}_avg80"] = ps["avg80%"]
        out_row[f"pull_{wn}_avg120"] = ps["avg120%"]
        out_row[f"pull_{wn}_l8"] = ps["l8_80%"]
        out_row[f"pull_{wn}_ex2_120"] = ps["exTop2_avg120%"]
        out_row[f"pull_{wn}_pval"] = ps["pval"]
        out_row[f"slot_{wn}_n"] = vm["n"]
        out_row[f"slot_{wn}_add"] = add_n
        out_row[f"slot_{wn}_drop"] = drop_n
        out_row[f"slot_{wn}_d_nav120%"] = round((vm["nav120x"] / max(bm["nav120x"], 1e-8) - 1.0) * 100.0, 2)
        out_row[f"slot_{wn}_d_ex2_120%"] = round((vm["exTop2_120x"] / max(bm["exTop2_120x"], 1e-8) - 1.0) * 100.0, 2)
        out_row[f"slot_{wn}_d_mdd120_pp"] = round(vm["mdd120%"] - bm["mdd120%"], 2)
    return out_row
