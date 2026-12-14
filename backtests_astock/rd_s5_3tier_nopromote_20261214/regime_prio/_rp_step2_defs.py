#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_rp_step2_defs.py — Candidate static & regime-dynamic priority rules for Step 2."""
from __future__ import annotations

from typing import Any
import _rp_common as rpc


def _pm(ov: dict[str, float]) -> dict[str, float]:
    d = dict(rpc.S45_PRIO_DEFAULT)
    d.update(ov)
    return d


def _sp(a: float, b: float, c: float) -> dict[str, float]:
    return {"s_20cm_l4_v11": float(a), "s_20cm_l2_inst": float(b), "s_20cm_l1_lowopen": float(c)}


def build_priority_candidates() -> list[tuple[str, str, list[tuple[float, float, dict | None, dict | None, bool]], bool]]:
    """Return list of (tag, group, regime_rules, default_phase)."""
    sp_def = rpc.S45_SUB_DEFAULT
    sp_412 = _sp(1, 3, 2)
    sp_142 = _sp(2, 3, 1)
    sp_241 = _sp(2, 1, 3)
    sp_eq = _sp(1, 1, 1)

    return [
        # Group A: Baselines
        ("P0_S45_Default", "BASE", [], True),
        ("P0_Flat_NoPhase", "BASE", [], False),

        # Group B: Intra-20cm Static & Dynamic
        ("P20_L4_L1_L2_All", "INTRA20_STATIC", [(-1e9, 1e9, None, sp_412, True)], True),
        ("P20_L1_L4_L2_All", "INTRA20_STATIC", [(-1e9, 1e9, None, sp_142, True)], True),
        ("P20_L2_L4_L1_All", "INTRA20_STATIC", [(-1e9, 1e9, None, sp_241, True)], True),
        ("P20_EqualScore_All", "INTRA20_STATIC", [(-1e9, 1e9, None, sp_eq, True)], True),
        ("P20_L4L1L2_17_20", "INTRA20_DYN", [(1.7, 2.0, None, sp_412, True)], True),
        ("P20_L4L1L2_ge13T", "INTRA20_DYN", [(1.3, 1e9, None, sp_412, True)], True),
        ("P20_L1gtL4_ge17T", "INTRA20_DYN", [(1.7, 1e9, None, sp_142, True)], True),
        ("P20_L1gtL4_ge20T", "INTRA20_DYN", [(2.0, 1e9, None, sp_142, True)], True),

        # Group C: 10cm Internal Swaps (Static & Dynamic)
        ("SW_SH_gt_S34_All", "MAIN10_STATIC", [(-1e9, 1e9, _pm({"s_high": 1.0, "s_3to4": 2.0}), None, True)], True),
        ("SW_SH_gt_S34_lt13T", "MAIN10_DYN", [(-1e9, 1.3, _pm({"s_high": 1.0, "s_3to4": 2.0}), None, True)], True),
        ("SW_SH_gt_S34_ge17T", "MAIN10_DYN", [(1.7, 1e9, _pm({"s_high": 1.0, "s_3to4": 2.0}), None, True)], True),
        ("SW_S23_gt_SH_All", "MAIN10_STATIC", [(-1e9, 1e9, _pm({"s_2to3": 1.5}), None, True)], True),
        ("SW_S23_gt_SH_ge20T", "MAIN10_DYN", [(2.0, 1e9, _pm({"s_2to3": 1.5}), None, True)], True),
        ("SW_S12_gt_S23_Flat_All", "MAIN10_STATIC", [(-1e9, 1e9, _pm({"s_1to2": 3.5}), None, False)], False),
        ("SW_S12_gt_S23_Flat_ge13T", "MAIN10_DYN", [(1.3, 1e9, _pm({"s_1to2": 3.5}), None, False)], True),
        ("SW_S12_gt_S23_Flat_17_20", "MAIN10_DYN", [(1.7, 2.0, _pm({"s_1to2": 3.5}), None, False)], True),
        ("SW_S12_gt_S23_Flat_ge17T", "MAIN10_DYN", [(1.7, 1e9, _pm({"s_1to2": 3.5}), None, False)], True),
        ("SW_S45_gt_S23_All", "MAIN10_STATIC", [(-1e9, 1e9, _pm({"s_4to5": 3.5}), None, True)], True),
        ("SW_S12_gt_S45_Flat_All", "MAIN10_STATIC", [(-1e9, 1e9, _pm({"s_1to2": 4.3}), None, False)], False),
        ("SW_10cm_EqualScore_Flat", "MAIN10_STATIC", [(-1e9, 1e9, _pm({"s_3to4": 1.0, "s_high": 1.0, "s_2to3": 1.0, "s_4to5": 1.0, "s_1to2": 1.0}), None, False)], False),

        # Group D: 20cm (L4 / All) vs 10cm (s_1to2 / s_2to3 / s_fangong)
        ("SW_L4_gt_S12_All", "L4_VS_10CM", [(-1e9, 1e9, _pm({"s_20cm_l4_v11": 4.8}), sp_def, True)], True),
        ("SW_L4_gt_S12_lt13T", "L4_VS_10CM_DYN", [(-1e9, 1.3, _pm({"s_20cm_l4_v11": 4.8}), sp_def, True)], True),
        ("SW_L4_gt_S12_ge13T", "L4_VS_10CM_DYN", [(1.3, 1e9, _pm({"s_20cm_l4_v11": 4.8}), sp_def, True)], True),
        ("SW_L4_gt_S12_ge20T", "L4_VS_10CM_DYN", [(2.0, 1e9, _pm({"s_20cm_l4_v11": 4.8}), sp_def, True)], True),
        ("SW_20cm_gt_S12_All", "L4_VS_10CM", [(-1e9, 1e9, _pm({"s_20cm_l4_v11": 4.8, "s_20cm_l2_inst": 4.85, "s_20cm_l1_lowopen": 4.9}), sp_def, True)], True),
        ("SW_20cm_gt_FG_All", "L4_VS_10CM", [(-1e9, 1e9, _pm({"s_20cm_l4_v11": 11.0, "s_20cm_l2_inst": 11.0, "s_20cm_l1_lowopen": 11.0}), sp_def, True)], True),
        ("SW_20cm_gt_FG_lt13T", "L4_VS_10CM_DYN", [(-1e9, 1.3, _pm({"s_20cm_l4_v11": 11.0, "s_20cm_l2_inst": 11.0, "s_20cm_l1_lowopen": 11.0}), sp_def, True)], True),
        ("SW_L4_gt_S12_lt13T_NoPh", "L4_VS_10CM_DYN", [(-1e9, 1.3, _pm({"s_20cm_l4_v11": 4.8}), sp_def, False)], True),
    ]


def atomic_bucket_ops() -> list[tuple[str, dict[str, float] | None, dict[str, float] | None, bool]]:
    """Atomic priority overrides tested independently per bucket in IS-Lock Walk-Forward."""
    sp_412 = _sp(1, 3, 2)
    sp_142 = _sp(2, 3, 1)
    sp_241 = _sp(2, 1, 3)
    return [
        ("DEF", None, None, True),
        ("FLAT", None, None, False),
        ("20_L4L1L2", None, sp_412, True),
        ("20_L1L4L2", None, sp_142, True),
        ("20_L2L4L1", None, sp_241, True),
        ("SH_gt_S34", _pm({"s_high": 1.0, "s_3to4": 2.0}), None, True),
        ("S23_gt_SH", _pm({"s_2to3": 1.5}), None, True),
        ("S12_gt_S23_Flat", _pm({"s_1to2": 3.5}), None, False),
        ("S45_gt_S23", _pm({"s_4to5": 3.5}), None, True),
        ("L4_gt_S12", _pm({"s_20cm_l4_v11": 4.8}), None, True),
        ("L4_gt_S12_Flat", _pm({"s_20cm_l4_v11": 4.8}), None, False),
        ("20cm_gt_FG", _pm({"s_20cm_l4_v11": 11.0, "s_20cm_l2_inst": 11.0, "s_20cm_l1_lowopen": 11.0}), None, True),
    ]
