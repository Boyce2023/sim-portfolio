#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g5_hooks_buy.py — Buy-side, Gate1-4 survivor, rerank & negative control hooks for Gate 5."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from run_partA_gate5 import _l4_f061_hook, _ten_cm_hooks
from step2_line2_injection import _l1_mod, _l2_mod, _merge_hooks, _s23_mod, _sh_mod


def is_clean_000030(ar: Any) -> bool:
    if ar is None:
        return False
    rk = getattr(ar, "target_kpl_corr_rank_60d", -1)
    c60 = getattr(ar, "tape_corr_60d", np.nan)
    mo = getattr(ar, "mainop_match_kpl", 0.0)
    return bool((rk is not None and rk > 30) and np.isfinite(c60) and (c60 < 0.05) and (float(mo or 0.0) <= 0.0))


def _all_strat_veto(auth_map: dict[tuple[str, str], Any], bad_fn: Any) -> dict[str, Any]:
    """Veto across ALL strategies (10cm/20cm/shigh/5ban/duli20/fangong) strictly at <=09:25."""
    def _filt(df: pd.DataFrame) -> pd.DataFrame:
        keep = [not bad_fn(auth_map.get((str(bd)[:10], str(c6).zfill(6))))
                for bd, c6 in zip(df["buy_date"], df["code6"])]
        return df.loc[keep].reset_index(drop=True)
    return {"post_pool": lambda v2, v3: (_filt(v2), _filt(v3))}


def build_buy_cases(ctx: dict[str, Any], auth_map: dict[tuple[str, str], Any]) -> list[tuple[str, str, dict[str, Any], Any]]:
    """Return list of (tag, group, hooks, custom_rank_wrapper_or_None)."""
    p23 = pd.concat([ctx["pit"]["23h"], ctx["pit"]["23t"]], ignore_index=True)
    p23_2124 = p23[p23["buy_date"] < "2025-01-01"]
    # Strictly 2021-2024 causal quantiles (ZERO 2025-2026 lookahead!)
    q25_sw2_t15 = float(p23_2124["sw2_top15_ex_ret_120d"].dropna().quantile(0.25))
    q25_kpl_t15 = float(p23_2124["kpl_top15_ex_ret_120d"].dropna().quantile(0.25))
    q25_kpl_foc = float(p23_2124["kpl_theme_focus_180d"].dropna().quantile(0.25))
    q25_tape_t15 = float(p23_2124["tape_top15_ex_ret"].dropna().quantile(0.25))
    q25_auth_nf = float(p23_2124["auth_tape_nonfin_score"].dropna().quantile(0.25))

    def _p2_l2_mask(p: pd.DataFrame) -> np.ndarray:
        rk = p["target_kpl_corr_rank_60d"].fillna(-1).to_numpy(float)
        c60 = p["tape_corr_60d"].fillna(99.0).to_numpy(float)
        return (rk > 15.0) & (c60 < 0.20)

    def _l2_score_delta(fn_d: Any) -> dict[str, Any]:
        return _l2_mod(delta_fn=fn_d)

    def _l2_veto(fn_m: Any) -> dict[str, Any]:
        return _l2_mod(None, mask_fn=fn_m)

    # Custom rank wrappers for P3 (No-Veto Rerank)
    def _wrap_demote_fringe_same_tier(base_rk: Any) -> Any:
        def _rk(r: dict[str, Any], dt: str, ctx_x: Any) -> tuple:
            t = base_rk(r, dt, ctx_x)
            ar = auth_map.get((str(r["buy_date"])[:10], str(r["code6"]).zfill(6)))
            bad = 1 if is_clean_000030(ar) else 0
            return (t[0], t[1], t[2], bad) + t[3:]
        return _rk

    def _wrap_demote_fringe_cross(base_rk: Any) -> Any:
        def _rk(r: dict[str, Any], dt: str, ctx_x: Any) -> tuple:
            t = base_rk(r, dt, ctx_x)
            ar = auth_map.get((str(r["buy_date"])[:10], str(r["code6"]).zfill(6)))
            bad = 1 if is_clean_000030(ar) else 0
            return (bad,) + t
        return _rk

    def _wrap_auth_score_same_tier(base_rk: Any) -> Any:
        def _rk(r: dict[str, Any], dt: str, ctx_x: Any) -> tuple:
            t = base_rk(r, dt, ctx_x)
            ar = auth_map.get((str(r["buy_date"])[:10], str(r["code6"]).zfill(6)))
            sc = float(getattr(ar, "auth_tape_nonfin_score", 0.0) or 0.0) if ar is not None else 0.0
            return (t[0], t[1], t[2], -sc) + t[3:]
        return _rk

    # Build Clean000030 keys for 1to2 within-strategy tiebreak
    fringe_keys = {k for k, ar in auth_map.items() if is_clean_000030(ar)}

    cases: list[tuple[str, str, dict[str, Any], Any]] = [
        ("00_BASE_S45_F061", "BASE", {}, None),
        # --- P1: AntiFake IR ColdWater90 / HardFalsify ---
        ("P1a_ALL_IR_Cold90_VETO", "P1_AntiFake", _all_strat_veto(auth_map, lambda a: a is not None and float(a.ir_neg_coldwater_90d or 0) > 0), None),
        ("P1b_ALL_IR_Cold90_ge2_VETO", "P1_AntiFake", _all_strat_veto(auth_map, lambda a: a is not None and float(a.ir_neg_coldwater_90d or 0) >= 2), None),
        ("P1c_ALL_HardFalsify_VETO", "P1_AntiFake", _all_strat_veto(auth_map, lambda a: a is not None and int(a.hard_falsify_flag or 0) == 1), None),
        ("P1d_2to3_IR_Cold90_VETO", "P1_AntiFake", _s23_mod(None, mask_fn=lambda p: p["ir_neg_coldwater_90d"].fillna(0).to_numpy(float) <= 0), None),
        ("P1e_L4_IR_Cold90_VETO", "P1_AntiFake", _l4_f061_hook(mask_fn=lambda p: p["ir_neg_coldwater_90d"].fillna(0).to_numpy(float) <= 0), None),
        ("P1f_2to3_L4_IR_Cold90_VETO", "P1_AntiFake", _merge_hooks(_s23_mod(None, mask_fn=lambda p: p["ir_neg_coldwater_90d"].fillna(0).to_numpy(float) <= 0), _l4_f061_hook(mask_fn=lambda p: p["ir_neg_coldwater_90d"].fillna(0).to_numpy(float) <= 0)), None),
        # --- P2: 20cm_L2 SoftPen & VETO TailWeak ---
        ("P2a_L2_TailWeak_pen5", "P2_L2_SoftPen", _l2_score_delta(lambda p: np.where(_p2_l2_mask(p), -5.0, 0.0)), None),
        ("P2b_L2_TailWeak_pen8", "P2_L2_SoftPen", _l2_score_delta(lambda p: np.where(_p2_l2_mask(p), -8.0, 0.0)), None),
        ("P2c_L2_TailWeak_VETO", "P2_L2_SoftPen", _l2_veto(lambda p: ~_p2_l2_mask(p)), None),
        # --- P3: No-Veto Rerank (within-tier & cross-strategy) ---
        ("P3a_Rerank_SameTier_AntiFringe", "P3_Rerank", {"_s12_custom_demote": fringe_keys}, _wrap_demote_fringe_same_tier),
        ("P3b_Rerank_CrossStrat_AntiFringe", "P3_Rerank", {"_s12_custom_demote": fringe_keys}, _wrap_demote_fringe_cross),
        ("P3c_Rerank_SameTier_AuthScore", "P3_Rerank", {}, _wrap_auth_score_same_tier),
        # --- Gate 1-4 Non-Financial Survivors (strict 21-24 causal quantiles) ---
        ("G14_2to3_sw2_t15_pen10", "G14_2to3", _s23_mod(delta_fn=lambda p: np.where(p["sw2_top15_ex_ret_120d"].fillna(-99).to_numpy(float) <= q25_sw2_t15, -10.0, 0.0)), None),
        ("G14_2to3_kpl_t15_strong_pen10", "G14_2to3", _s23_mod(delta_fn=lambda p: np.where(p["t1_strong_day"].to_numpy(bool) & (p["kpl_top15_ex_ret_120d"].fillna(-99).to_numpy(float) <= q25_kpl_t15), -10.0, 0.0)), None),
        ("G14_2to3_kpl_foc_strong_pen10", "G14_2to3", _s23_mod(delta_fn=lambda p: np.where(p["t1_strong_day"].to_numpy(bool) & (p["kpl_theme_focus_180d"].fillna(0).to_numpy(float) <= max(0.0, q25_kpl_foc)), -10.0, 0.0)), None),
        ("G14_2to3_kpl_foc_strong_VETO", "G14_2to3", _s23_mod(None, mask_fn=lambda p: ~(p["t1_strong_day"].to_numpy(bool) & (p["kpl_theme_focus_180d"].fillna(0).to_numpy(float) <= max(0.0, q25_kpl_foc)))), None),
        ("G14_2to3_auth_nf_pen10", "G14_2to3", _s23_mod(delta_fn=lambda p: np.where(p["auth_tape_nonfin_score"].fillna(-1).to_numpy(float) <= q25_auth_nf, -10.0, 0.0)), None),
        ("G14_2to3_auth_nf_strong_pen10", "G14_2to3", _s23_mod(delta_fn=lambda p: np.where(p["t1_strong_day"].to_numpy(bool) & (p["auth_tape_nonfin_score"].fillna(-1).to_numpy(float) <= q25_auth_nf), -10.0, 0.0)), None),
        ("G14_2to3_tape_t15_strong_pen10", "G14_2to3", _s23_mod(delta_fn=lambda p: np.where(p["t1_strong_day"].to_numpy(bool) & (p["tape_top15_ex_ret"].fillna(-99).to_numpy(float) <= q25_tape_t15), -10.0, 0.0)), None),
        ("G14_L4_mainop_rev_pos5", "G14_20cm", _l4_f061_hook(delta_fn=lambda p: np.clip(p["mainop_match_rev_pct"].fillna(0).to_numpy(float), 0.0, 1.0) * 5.0), None),
        ("G14_L2_mainop_match_pos5", "G14_20cm", _l2_score_delta(lambda p: np.clip(p["mainop_match_kpl"].fillna(0).to_numpy(float), 0.0, 1.0) * 5.0), None),
        ("G14_L2_mainop_rev_pos10", "G14_20cm", _l2_score_delta(lambda p: np.clip(p["mainop_match_rev_pct"].fillna(0).to_numpy(float), 0.0, 1.0) * 10.0), None),
        ("G14_L2_mainop_new_pos5", "G14_20cm", _l2_score_delta(lambda p: np.where(p["mainop_new_match_kpl"].fillna(0).to_numpy(float) > 0.5, 5.0, 0.0)), None),
        # --- Trap T9 Verification on 20cm L1 ---
        ("T9_L1_tape_sync_pos5", "Trap_T9_L1", _l1_mod(delta_fn=lambda p: np.clip(p["tape_main_up_sync_score"].fillna(0).to_numpy(float) / 100.0, 0.0, 1.0) * 5.0), None),
        ("T9_L1_kpl_focus_pos5", "Trap_T9_L1", _l1_mod(delta_fn=lambda p: np.clip(p["kpl_theme_focus_180d"].fillna(0).to_numpy(float), 0.0, 1.0) * 5.0), None),
        ("T9_L1_BARE_THR67_CTRL", "Trap_T9_L1", _l1_mod(delta_fn=lambda p: np.full(len(p), 3.0)), None),
        # --- Negative Controls (Mechanism Proof in Full Portfolio) ---
        ("CTRL_HardVeto_AllNonOrtho", "CTRL_Neg", _all_strat_veto(auth_map, lambda a: a is None or int(a.is_orthodox_union or 0) == 0), None),
        ("CTRL_HardVeto_CorrLt020", "CTRL_Neg", _all_strat_veto(auth_map, lambda a: a is None or not np.isfinite(a.tape_corr_60d) or float(a.tape_corr_60d) < 0.20), None),
        ("CTRL_InstBroker_Ge1_Only", "CTRL_Neg", _all_strat_veto(auth_map, lambda a: a is None or int(a.broker_org_cnt_180d or 0) < 1), None),
    ]
    return cases
