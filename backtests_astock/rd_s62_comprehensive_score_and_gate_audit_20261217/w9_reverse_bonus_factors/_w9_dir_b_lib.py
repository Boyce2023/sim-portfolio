#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w9_dir_b_lib.py — Load extra atomized columns for Direction B factors & gates."""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd

from _w9_common import DECAY_CACHE, RAW_1TO2_PKL, W4_DIR, W8_DIR, WINDOWS_5Y
from _w9_eval_lib import compute_mtm_single, eval_pulled_in_cohort, pick_strategy_slot


def enrich_dir_b_columns(full: pd.DataFrame) -> pd.DataFrame:
    """Merge extra factor columns from raw caches onto w9_full_pools for Direction B."""
    out = full.copy()
    out["row_id"] = np.arange(len(out))

    # 1. s_1to2
    r12 = pd.read_pickle(RAW_1TO2_PKL)[["dt", "c6", "f_bon_tp_ht", "f_v18_cap"]].copy()
    r12["buy_date"] = r12["dt"].astype(str).str[:10]
    r12["code6"] = r12["c6"].astype(str).str.zfill(6)
    r12["sid"] = "s_1to2"
    r12 = r12.drop(columns=["dt", "c6"]).drop_duplicates(["sid", "buy_date", "code6"])

    # 2. s_3to4
    w34 = pickle.load(open(W4_DIR / "_cache/w4_3to4_full_pool.pkl", "rb"))[["dt", "c6", "f_T19_fb_yz", "f_T11_ex_reg"]].copy()
    w34["buy_date"] = w34["dt"].astype(str).str[:10]
    w34["code6"] = w34["c6"].astype(str).str.zfill(6)
    w34["sid"] = "s_3to4"
    w34 = w34.drop(columns=["dt", "c6"]).drop_duplicates(["sid", "buy_date", "code6"])

    # 3. s_4to5
    w45 = pickle.load(open(W4_DIR / "_cache/w4_4to5_full_pool.pkl", "rb"))[["dt", "c6", "f45_env_jan_may"]].copy()
    w45["buy_date"] = w45["dt"].astype(str).str[:10]
    w45["code6"] = w45["c6"].astype(str).str.zfill(6)
    w45["sid"] = "s_4to5"
    w45 = w45.drop(columns=["dt", "c6"]).drop_duplicates(["sid", "buy_date", "code6"])

    # 4. s_high
    wsh = pickle.load(open(W4_DIR / "_cache/w4_shigh_full_pool.pkl", "rb"))[["buy_date", "code6", "f_tech", "f_early_seal", "f_lock_fmcap"]].copy()
    wsh["buy_date"] = wsh["buy_date"].astype(str).str[:10]
    wsh["code6"] = wsh["code6"].astype(str).str.zfill(6)
    wsh["sid"] = "s_high"
    wsh = wsh.drop_duplicates(["sid", "buy_date", "code6"])

    # 5. s_20cm_l4_v11
    l4 = pd.read_parquet(W8_DIR / "_cache/l4_5y_pool.parquet", columns=["buy_date", "code6", "f_op", "f_dist3", "f_inst"]).copy()
    l4["buy_date"] = l4["buy_date"].astype(str).str[:10]
    l4["code6"] = l4["code6"].astype(str).str.zfill(6)
    l4["sid"] = "s_20cm_l4_v11"
    l4 = l4.drop_duplicates(["sid", "buy_date", "code6"])

    for ext in (r12, w34, w45, wsh, l4):
        out = out.merge(ext, on=["sid", "buy_date", "code6"], how="left")
    return out.sort_values("row_id").drop(columns=["row_id"]).reset_index(drop=True)


def eval_dir_b_variant(
    df_s: pd.DataFrame,
    sid: str,
    item_name: str,
    kind: str,
    mode_tag: str,
    desc: str,
    sc_new: np.ndarray,
    g_new: np.ndarray,
    score_col_base: str,
    bm0: dict[str, dict[str, Any]],
    bkeys0: dict[str, set[tuple[str, str]]],
    cal: list[str],
    c300: np.ndarray,
) -> dict[str, Any]:
    g0 = df_s["gates_active"].to_numpy(bool)
    sc0 = df_s[score_col_base].to_numpy(float)
    thr = df_s["thr"].to_numpy(float)
    pass0 = g0 & (sc0 >= thr)
    pass1 = g_new & (sc_new >= thr)
    added_pool = df_s.loc[pass1 & (~pass0)].copy()
    dropped_pool = df_s.loc[pass0 & (~pass1)].copy()

    add_stats = eval_pulled_in_cohort(added_pool, df_s.loc[pass0])
    drp_stats = eval_pulled_in_cohort(dropped_pool, df_s.loc[pass0])

    sub = df_s.loc[pass1].copy()
    sub["_sc_new"] = sc_new[pass1]
    pk = pick_strategy_slot(sub, sid, use_score_col="_sc_new")
    pk_m = compute_mtm_single(pk, cal, c300, WINDOWS_5Y)

    row: dict[str, Any] = {
        "base_type": "F_Joint" if score_col_base == "score_oh3" else "P0",
        "sid": sid, "item": item_name, "kind": kind, "mode_tag": mode_tag, "desc": desc,
        "pool_add_n": int(len(added_pool)), "pool_drop_n": int(len(dropped_pool)),
    }
    for wn, lo, hi in WINDOWS_5Y:
        as_, ds_, bm, vm = add_stats[wn], drp_stats[wn], bm0[wn], pk_m[wn]
        st = pk[(pk["buy_date"] >= lo) & (pk["buy_date"] <= hi)] if not pk.empty else pk
        vk = {(str(r.buy_date)[:10], str(r.code6).zfill(6)) for r in st.itertuples(index=False)} if not st.empty else set()
        bk = bkeys0[wn]
        row[f"add_{wn}_n"] = as_["n"]
        row[f"add_{wn}_wr120"] = as_["wr120%"]
        row[f"add_{wn}_avg120"] = as_["avg120%"]
        row[f"add_{wn}_ex2_120"] = as_["exTop2_avg120%"]
        row[f"add_{wn}_pval"] = as_["pval"]
        row[f"drp_{wn}_n"] = ds_["n"]
        row[f"drp_{wn}_avg120"] = ds_["avg120%"]
        row[f"slot_{wn}_n"] = vm["n"]
        row[f"slot_{wn}_add"] = sum(1 for k in vk if k not in bk)
        row[f"slot_{wn}_drop"] = sum(1 for k in bk if k not in vk)
        row[f"slot_{wn}_d_nav120%"] = round((vm["nav120x"] / max(bm["nav120x"], 1e-8) - 1.0) * 100.0, 2)
        row[f"slot_{wn}_d_ex2_120%"] = round((vm["exTop2_120x"] / max(bm["exTop2_120x"], 1e-8) - 1.0) * 100.0, 2)
        row[f"slot_{wn}_d_mdd120_pp"] = round(vm["mdd120%"] - bm["mdd120%"], 2)
    return row
