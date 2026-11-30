#!/usr/bin/env python3
"""Exp 2 (S1 -> S2) variant registry and clean candidate scoring hook."""
from __future__ import annotations

import copy
from contextlib import contextmanager

import numpy as np

from meeting_common import WEIGHT_GRID
import s2_v4_seal_engine as se2


@contextmanager
def s1_in_s2_score_hook(s1_feats: dict):
    """Temporarily wrap s2_v4_seal_engine._score_v4_candidates without editing upstream files."""
    orig_score = se2._score_v4_candidates

    def _wrapped(env, t_sig: int, t_cur: int, mode: str, cands: np.ndarray, cfg: dict):
        spec = cfg.get("_s1_spec")
        if spec is None or mode not in spec["modes"] or len(cands) == 0 or t_sig >= 2647:
            return orig_score(env, t_sig, t_cur, mode, cands, cfg)

        kind = spec["kind"]
        feat_nm = spec["feat"]
        w = float(spec["w"])
        s1_arr = s1_feats[feat_nm]

        if kind == "pol_gate_only":
            if not bool(s1_feats[spec.get("pol_win", "pol_win20")][t_sig]):
                return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
            sel_j, sel_sc = orig_score(env, t_sig, t_cur, mode, cands, cfg)
            if len(sel_j) == 0:
                return sel_j, sel_sc
            nv = sel_sc + w * s1_arr[t_sig, sel_j].astype(np.float64)
            ord_i = np.argsort(-nv, kind="mergesort")
            return sel_j[ord_i].astype(np.int32), nv[ord_i].astype(np.float64)

        if kind == "post_rerank":
            sel_j, sel_sc = orig_score(env, t_sig, t_cur, mode, cands, cfg)
            if len(sel_j) <= 1:
                return sel_j, sel_sc
            nv = sel_sc + w * s1_arr[t_sig, sel_j].astype(np.float64)
            ord_i = np.argsort(-nv, kind="mergesort")
            return sel_j[ord_i].astype(np.int32), nv[ord_i].astype(np.float64)

        # pre_gate or pol_boost: evaluate raw S2 scores first via shadow score_min=-999, then add S1 & reapply score_min
        mode_key = {
            "MODE_1_UNIPOLAR": "m1",
            "MODE_2A_BULL": "m2a",
            "MODE_2B_CHOP": "m2b",
            "MODE_TMT_OVERSOLD": "mtmt",
            "MODE_3_PHARMA": "m3",
            "MODE_3_CONS": "m3",
            "MODE_3_DIV": "m3",
        }[mode]
        orig_sc_min = float(cfg.get(mode_key, {}).get("score_min", 0.7))
        shadow = cfg.get("_shadow_cfg")
        if shadow is None:
            shadow = {k: (dict(v) if k in ("m1", "m2a", "m2b", "mtmt", "m3") and isinstance(v, dict) else v) for k, v in cfg.items() if k != "_s1_spec"}
            for mk in ("m1", "m2a", "m2b", "mtmt", "m3"):
                if mk in shadow and isinstance(shadow[mk], dict):
                    shadow[mk]["score_min"] = -999.0
            cfg["_shadow_cfg"] = shadow

        cand_j, raw_sc = orig_score(env, t_sig, t_cur, mode, cands, shadow)
        if len(cand_j) == 0:
            return cand_j, raw_sc
        if kind == "pol_boost":
            w_eff = w if bool(s1_feats[spec.get("pol_win", "pol_win20")][t_sig]) else 0.0
        else:
            w_eff = w
        new_sc = raw_sc + w_eff * s1_arr[t_sig, cand_j].astype(np.float64)
        keep = new_sc >= orig_sc_min
        if not np.any(keep):
            return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
        kj = cand_j[keep]
        ks = new_sc[keep]
        ord_i = np.argsort(-ks, kind="mergesort")
        return kj[ord_i].astype(np.int32), ks[ord_i].astype(np.float64)

    se2._score_v4_candidates = _wrapped
    try:
        yield
    finally:
        se2._score_v4_candidates = orig_score


def build_exp2_variant_specs(sealed: dict) -> list[dict]:
    """Low-DOF S1 -> S2 ablation variants across Targets A, B, C (locked on IS 2016-2023)."""
    sh0 = sealed["shield_cfg"]
    bu0 = sealed["burst_cfg"]
    specs: list[dict] = []

    def _add(vid: str, target: str, family: str, feat: str, w: float, sh_fn, bu_fn):
        specs.append({
            "id": vid, "target": target, "family": family, "feat": feat, "w": w,
            "make_cfgs": lambda ww=w, sf=sh_fn, bf=bu_fn: (sf(ww), bf(ww)),
        })

    def _clone_pair(enable_m2b=False, enable_mtmt=False, m2b_min=None, mtmt_min=None, spec_sh=None, spec_bu=None):
        s = copy.deepcopy(sh0)
        b = copy.deepcopy(bu0)
        for c, sp in ((s, spec_sh), (b, spec_bu)):
            if enable_m2b:
                c["enable_m2b"] = True
            if enable_mtmt:
                c["enable_mtmt"] = True
            if m2b_min is not None:
                c["m2b"]["score_min"] = float(m2b_min)
            if mtmt_min is not None:
                c["mtmt"]["score_min"] = float(mtmt_min)
            if sp is not None:
                c["_s1_spec"] = sp
        return s, b

    # Target A1: STATE_2 MODE_2A_BULL pre_gate & post_rerank across S1 core factors
    for fn in ("S1_RES_10Y", "S1_RES_BURST", "S1_D307_SCIS", "S1_CORE_MIX"):
        for kind in ("pre_gate", "post_rerank"):
            fam = f"A1_M2A_{kind}__{fn}"
            for w in WEIGHT_GRID:
                sp = lambda ww, k=kind, f=fn: {"kind": k, "feat": f, "w": ww, "modes": ("MODE_2A_BULL",)}
                _add(f"{fam}__w{int(w*100)}", "Target_A_M2A", fam, fn, w, lambda ww, s=sp: _clone_pair(spec_sh=s(ww), spec_bu=s(ww))[0], lambda ww, s=sp: _clone_pair(spec_sh=s(ww), spec_bu=s(ww))[1])

    # Target A2: Enable MODE_2B_CHOP with S1 CORE_MIX / S1_RES_10Y + M2B baseline check
    _add("A2_M2B_BASE_CTRL", "Target_A_M2B", "A2_M2B_CTRL", "NONE", 0.0, lambda ww: _clone_pair(enable_m2b=True)[0], lambda ww: _clone_pair(enable_m2b=True)[1])
    for m2b_min in (0.60, 0.90):
        for fn in ("S1_CORE_MIX", "S1_RES_10Y"):
            fam = f"A2_M2B_min{int(m2b_min*100)}__{fn}"
            for w in WEIGHT_GRID:
                _add(
                    f"{fam}__w{int(w*100)}", "Target_A_M2B", fam, fn, w,
                    lambda ww, mm=m2b_min, f=fn: _clone_pair(enable_m2b=True, m2b_min=mm, spec_sh={"kind": "pre_gate", "feat": f, "w": ww, "modes": ("MODE_2B_CHOP",)})[0],
                    lambda ww, mm=m2b_min, f=fn: _clone_pair(enable_m2b=True, m2b_min=mm, spec_bu={"kind": "pre_gate", "feat": f, "w": ww, "modes": ("MODE_2B_CHOP",)})[1],
                )

    # Target A3: Policy-bottom pulse boost into STATE_2 (M2A + M2B)
    for fn in ("S1_CORE_MIX", "S1_D307_SCIS"):
        fam = f"A3_PolPulse_M2A__{fn}"
        for w in WEIGHT_GRID:
            _add(
                f"{fam}__w{int(w*100)}", "Target_A_PolPulse", fam, fn, w,
                lambda ww, f=fn: _clone_pair(spec_sh={"kind": "pol_boost", "feat": f, "w": ww, "pol_win": "pol_win20", "modes": ("MODE_2A_BULL",)})[0],
                lambda ww, f=fn: _clone_pair(spec_bu={"kind": "pol_boost", "feat": f, "w": ww, "pol_win": "pol_win20", "modes": ("MODE_2A_BULL",)})[1],
            )

    # Target B: TMT_REV (MODE_TMT_OVERSOLD) isolated control + S1 injection + Policy-gated TMT_REV
    _add("B0_MTMT_CLEAN_CTRL", "Target_B_TMTREV", "B0_MTMT_CTRL", "NONE", 0.0, lambda ww: _clone_pair(enable_mtmt=True)[0], lambda ww: _clone_pair(enable_mtmt=True)[1])
    for kind in ("pre_gate", "pol_gate_only"):
        for fn in ("S1_CORE_MIX", "S1_RES_10Y", "S1_D307_SCIS"):
            fam = f"B1_MTMT_{kind}__{fn}"
            for w in WEIGHT_GRID:
                _add(
                    f"{fam}__w{int(w*100)}", "Target_B_TMTREV", fam, fn, w,
                    lambda ww, k=kind, f=fn: _clone_pair(enable_mtmt=True, spec_sh={"kind": k, "feat": f, "w": ww, "pol_win": "pol_win20", "modes": ("MODE_TMT_OVERSOLD",)})[0],
                    lambda ww, k=kind, f=fn: _clone_pair(enable_mtmt=True, spec_bu={"kind": k, "feat": f, "w": ww, "pol_win": "pol_win20", "modes": ("MODE_TMT_OVERSOLD",)})[1],
                )

    # Target C: Global BURST / SHIELD / Asymmetric / Policy-Pulse S1 injection
    all_m = ("MODE_1_UNIPOLAR", "MODE_2A_BULL", "MODE_3_PHARMA", "MODE_3_CONS", "MODE_3_DIV")
    for fn in ("S1_RES_10Y", "S1_CORE_MIX", "S1_D307_SCIS"):
        fam_b = f"C1_BurstOnly__{fn}"
        fam_g = f"C2_BothRails__{fn}"
        for w in WEIGHT_GRID:
            _add(f"{fam_b}__w{int(w*100)}", "Target_C_Global", fam_b, fn, w, lambda ww: copy.deepcopy(sh0), lambda ww, f=fn: _clone_pair(spec_bu={"kind": "pre_gate", "feat": f, "w": ww, "modes": all_m})[1])
            _add(f"{fam_g}__w{int(w*100)}", "Target_C_Global", fam_g, fn, w, lambda ww, f=fn: _clone_pair(spec_sh={"kind": "pre_gate", "feat": f, "w": ww, "modes": all_m})[0], lambda ww, f=fn: _clone_pair(spec_bu={"kind": "pre_gate", "feat": f, "w": ww, "modes": all_m})[1])

    # C3 Asymmetric (Shield=D307_SCIS, Burst=RES_10Y) + C4 Global PolPulse
    for w in WEIGHT_GRID:
        _add(f"C3_AsymRail__w{int(w*100)}", "Target_C_Global", "C3_AsymRail", "SH:D307+BU:RES", w, lambda ww: _clone_pair(spec_sh={"kind": "pre_gate", "feat": "S1_D307_SCIS", "w": ww, "modes": all_m})[0], lambda ww: _clone_pair(spec_bu={"kind": "pre_gate", "feat": "S1_RES_10Y", "w": ww, "modes": all_m})[1])
        _add(f"C4_GlobalPolPulse__w{int(w*100)}", "Target_C_Global", "C4_GlobalPolPulse", "POL20+CORE", w, lambda ww: _clone_pair(spec_sh={"kind": "pol_boost", "feat": "S1_CORE_MIX", "w": ww, "pol_win": "pol_win20", "modes": all_m})[0], lambda ww: _clone_pair(spec_bu={"kind": "pol_boost", "feat": "S1_CORE_MIX", "w": ww, "pol_win": "pol_win20", "modes": all_m})[1])

    return specs
