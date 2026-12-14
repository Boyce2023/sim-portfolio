#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g5_auth_loader.py — Load S4.5+F061 context & strictly PIT authenticity_pit_5y features."""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
AUTH_PQ = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
SW2_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
LINE23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
OLD_T3 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
OLD_T4 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track4_refined_3dir_gate5"
for _p in (LINE23, OLD_T3, OLD_T4):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_joint_engine import assemble_with_hooks, init_s45_context
from run_partA_gate5 import _l4_f061_hook
import _fm_daybyday_engine as fe
import _jw_common as jwc

AUTH_COLS = [
    "date", "code6", "sw2_ex_corr_60d", "sw2_top15_ex_ret_120d", "kpl_ex_corr_20d", "kpl_ex_corr_60d",
    "kpl_top15_ex_ret_120d", "kpl_market_core_tier", "kpl_on_t1", "kpl_theme_cnt_180d", "kpl_is_first_label",
    "kpl_theme_focus_180d", "kpl_early_pioneer", "sw2_purity_in_theme", "mainop_match_kpl", "mainop_match_rev_pct",
    "mainop_new_match_kpl", "sw_match_kpl", "mainbiz_match_kpl", "mainbiz_tier",
    "target_kpl_corr_rank_20d", "target_kpl_corr_rank_60d", "target_kpl_corr_pct_60d", "revealed_regime_shift",
    "is_orthodox_union", "broker_org_cnt_180d", "broker_hit_theme_180d", "fund_cnt_pit", "inst_survey_cnt_180d",
    "notice_abn_clarify_90d", "ir_pos_supply_180d", "ir_neg_coldwater_90d", "ir_neg_coldwater_180d",
    "tape_corr_60d", "tape_top15_ex_ret", "tape_main_up_sync_score", "hard_falsify_flag",
    "auth_tape_nonfin_score", "auth_nonfin_tier", "auth_inst_trad_score",
]


def _build_pit_strong_day_set(need_sig_dates: set[str]) -> set[tuple[str, str]]:
    """Strictly PIT T-1 strong sector/market day: SW2 ZT>=3 (PIT sw2) or market ZT>=75."""
    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "is_zt", "mkt"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc[sfc["date"].isin(need_sig_dates) & sfc["mkt"].isin(["SH10", "SZ10", "20cm"]) & sfc["is_zt"].fillna(False)].copy()
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sw = pd.read_parquet(SW2_PQ, columns=["code", "start_date", "end_date", "sw2"])
    sw["code6"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    m = sfc.merge(sw[["code6", "sd", "ed", "sw2"]], on="code6", how="left")
    m = m[(m["sd"].isna()) | ((m["date"] >= m["sd"]) & (m["date"] <= m["ed"]))].drop_duplicates(["date", "code6"])
    m["sw2"] = m["sw2"].fillna("NONE")
    sw_cnt = m.groupby(["date", "sw2"])["code6"].transform("count")
    mkt_cnt = m.groupby("date")["code6"].transform("count")
    strong = m[((m["sw2"] != "NONE") & (sw_cnt >= 3)) | (mkt_cnt >= 75)]
    return set(zip(strong["date"], strong["code6"]))


def load_gate5_auth_context() -> dict[str, Any]:
    ctx = init_s45_context()
    base = ctx["base"]
    rp = base["raw_pit"]
    b2, b3 = assemble_with_hooks(ctx, _l4_f061_hook())
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    rb2 = fe.run_daybyday_forward_mirror(base["assets"], b2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    rb3 = fe.run_daybyday_forward_mirror(base["assets"], b3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    need_codes = set()
    need_sig = set()
    for p in ctx["pit"].values():
        need_codes.update(p["code6"].astype(str).str.zfill(6).unique())
        need_sig.update(p["sig_date"].astype(str).str[:10].unique())
    for df_b in (b2, b3):
        need_codes.update(df_b["code6"].astype(str).str.zfill(6).unique())
    strong_t1 = _build_pit_strong_day_set(need_sig)

    auth = pd.read_parquet(AUTH_PQ, columns=AUTH_COLS, filters=[("code6", "in", sorted(need_codes))])
    auth["date"] = auth["date"].astype(str).str[:10]
    auth["code6"] = auth["code6"].astype(str).str.zfill(6)
    auth = auth.drop_duplicates(["date", "code6"], keep="first")
    auth_map = {(r.date, r.code6): r for r in auth.itertuples(index=False)}

    # Attach auth cols to all 9 aligned ctx['pit'] tables on (buy_date == auth.date, code6)
    drop_ov = [c for c in AUTH_COLS if c not in ("date", "code6")]
    for k, pdf in list(ctx["pit"].items()):
        p2 = pdf.drop(columns=[c for c in drop_ov if c in pdf.columns], errors="ignore").copy()
        p2["buy_date"] = p2["buy_date"].astype(str).str[:10]
        p2["code6"] = p2["code6"].astype(str).str.zfill(6)
        m = p2.merge(auth, left_on=["buy_date", "code6"], right_on=["date", "code6"], how="left").drop(columns=["date"])
        m["t1_strong_day"] = [((str(sd)[:10], str(c6).zfill(6)) in strong_t1) for sd, c6 in zip(m["sig_date"], m["code6"])]
        ctx["pit"][k] = m

    return {"ctx": ctx, "b2": b2, "b3": b3, "rb2": rb2, "rb3": rb3, "auth_map": auth_map, "strong_t1": strong_t1}
