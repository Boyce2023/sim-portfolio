#!/usr/bin/env python3
"""Exp 1 (S2 -> S1) injection variant builders (4 structural families, 100% causal <= T-1 PIT)."""
from __future__ import annotations

from typing import Callable

import numpy as np

from meeting_common import WEIGHT_GRID, cs_rank01_row


def build_exp1_hook_registry(env, ks_eng, feats: dict) -> list[dict]:
    """
    Build all low-DOF S2 -> S1 injection specs across 4 clean families.
    Each spec has: id, family, feat, w, make_hook(w_override=None).
    """
    sw2_rk = feats["stock_sw2_rank"]
    s2_comp = feats["S2_BURST_COMP"]
    adj_c = env.adj_c_ff

    def _ret5_dd20_row(t: int) -> tuple[np.ndarray, np.ndarray]:
        r5 = (adj_c[t] / np.maximum(adj_c[max(0, t - 5)], 1e-6) - 1.0) if t >= 5 else np.zeros(env.N, dtype=np.float32)
        w = adj_c[max(0, t - 19) : t + 1]
        hi = np.nanmax(np.where(np.isfinite(w), w, -np.inf), axis=0)
        dd = np.where(np.isfinite(hi) & (hi > 0), adj_c[t] / np.maximum(hi, 1e-6) - 1.0, 0.0)
        return r5, dd

    ks_cache: dict[tuple[str, str], bool] = {}

    def _filter_ks(t_sig: int, cand_idx: np.ndarray) -> np.ndarray:
        if len(cand_idx) == 0:
            return cand_idx
        t_ent = t_sig + 1
        d_ent = str(env.dates[t_ent])
        miss = [j for j in cand_idx if (d_ent, str(env.tickers[int(j)])) not in ks_cache]
        if miss:
            ev = ks_eng.evaluate_pairs([d_ent] * len(miss), [str(env.tickers[int(j)]) for j in miss], mode="full_pit")
            for j, hk in zip(miss, ev["hard_kill"].to_numpy(bool)):
                ks_cache[(d_ent, str(env.tickers[int(j)]))] = bool(hk)
        keep = [not ks_cache[(d_ent, str(env.tickers[int(j)]))] for j in cand_idx]
        return cand_idx[np.asarray(keep, dtype=bool)]

    def _make_fuse_cd4(feat_nm: str) -> Callable[[float], Callable]:
        arr = feats[feat_nm]

        def _mk(w: float):
            def _hook(t: int, arch: str, idx: np.ndarray, vals: np.ndarray):
                if arch != "CD4_UX2_W2AC" or len(idx) == 0:
                    return idx, vals
                nv = vals + float(w) * arr[t, idx].astype(np.float64)
                ord_i = np.argsort(-nv, kind="mergesort")
                return idx[ord_i].astype(np.int32), nv[ord_i].astype(np.float64)

            return _hook

        return _mk

    def _make_fuse_allburst(feat_nm: str) -> Callable[[float], Callable]:
        arr = feats[feat_nm]

        def _mk(w: float):
            def _hook(t: int, arch: str, idx: np.ndarray, vals: np.ndarray):
                if len(idx) == 0:
                    return idx, vals
                nv = vals + float(w) * arr[t, idx].astype(np.float64)
                ord_i = np.argsort(-nv, kind="mergesort")
                return idx[ord_i].astype(np.int32), nv[ord_i].astype(np.float64)

            return _hook

        return _mk

    def _make_softgate(top_k: int, cd4_only: bool) -> Callable[[float], Callable]:
        def _mk(w: float):
            def _hook(t: int, arch: str, idx: np.ndarray, vals: np.ndarray):
                if (cd4_only and arch != "CD4_UX2_W2AC") or len(idx) == 0:
                    return idx, vals
                in_k = (sw2_rk[t, idx] <= top_k).astype(np.float64)
                # centered or positive bonus for top-K prosperous SW2 industries
                nv = vals + float(w) * in_k
                ord_i = np.argsort(-nv, kind="mergesort")
                return idx[ord_i].astype(np.int32), nv[ord_i].astype(np.float64)

            return _hook

        return _mk

    def _make_relay(mode_nm: str) -> Callable[[float], Callable]:
        def _mk(w: float):
            def _hook(t: int, arch: str, idx: np.ndarray, vals: np.ndarray):
                if arch != "CD4_UX2_W2AC" or t + 1 >= env.T:
                    return idx, vals
                t_ent = t + 1
                gap = env.adj_open[t_ent] / np.maximum(env.adj_c_ff[t], 1e-9) - 1.0
                base_liq = (
                    env.is_non_bj
                    & (~env.is_st[t])
                    & (env.dl[t] >= 60)
                    & (env.amt20_yi[t] >= 2.0)
                    & env.buy_open[t_ent]
                    & (gap >= -0.025)
                    & (gap <= 0.055)
                )
                is20 = env.is_cyb | env.is_kcb
                pe = env.pe_ttm_pit[t]
                pe_ok = (~np.isfinite(pe)) | ((pe > 0) & (pe <= 90.0))

                if mode_nm == "Rel_20cm_Top10SW2":
                    m = base_liq & is20 & (env.dd60[t] <= -0.05) & (env.ret_1d[t] >= 0.03) & (sw2_rk[t] <= 10)
                    cands = _filter_ks(t, np.flatnonzero(m))
                    if len(cands) == 0:
                        return idx, vals
                    sc_s1 = cs_rank01_row(-env.dd60[t], m)[cands]
                    sc = float(1.0 - w) * sc_s1 + float(w) * s2_comp[t, cands].astype(np.float64)
                elif mode_nm == "Rel_AllBd_Top5SW2":
                    r5_t, dd20_t = _ret5_dd20_row(t)
                    m = base_liq & pe_ok & (r5_t <= 0.08) & (dd20_t <= -0.02) & (sw2_rk[t] <= 5)
                    cands = _filter_ks(t, np.flatnonzero(m))
                    if len(cands) == 0:
                        return idx, vals
                    sc_pull = cs_rank01_row(-r5_t, m)[cands]
                    sc = float(w) * s2_comp[t, cands].astype(np.float64) + float(1.0 - w) * sc_pull
                else:  # Rel_Union_CD4_Top5
                    r5_t, dd20_t = _ret5_dd20_row(t)
                    m_top = base_liq & pe_ok & (r5_t <= 0.06) & (dd20_t <= -0.03) & (sw2_rk[t] <= 5)
                    c_top = _filter_ks(t, np.flatnonzero(m_top))
                    c_all = np.unique(np.concatenate([idx, c_top])).astype(np.int32)
                    if len(c_all) == 0:
                        return idx, vals
                    # map original cd4 score (0..1 rank) + S2_BURST_COMP
                    cd4_map = {int(j): float(v) for j, v in zip(idx, vals)}
                    sc_base = np.array([cd4_map.get(int(j), 0.35) for j in c_all], dtype=np.float64)
                    sc = sc_base + float(w) * s2_comp[t, c_all].astype(np.float64) + 0.10 * (sw2_rk[t, c_all] <= 5)
                    cands = c_all

                ord_i = np.argsort(-sc, kind="mergesort")
                return cands[ord_i].astype(np.int32), sc[ord_i].astype(np.float64)

            return _hook

        return _mk

    specs: list[dict] = []
    feats_5 = ("S2_SW2_PROSP", "S2_FWD_ORDER", "S2_PM_FUND", "S2_SW_BR_LDR", "S2_BURST_COMP", "S2_V4_PILLAR_21")
    for fn in feats_5:
        mk_cd4 = _make_fuse_cd4(fn)
        mk_all = _make_fuse_allburst(fn)
        for w in WEIGHT_GRID:
            specs.append({"id": f"FuseCD4__{fn}__w{int(w*100)}", "family": f"FuseCD4__{fn}", "feat": fn, "w": w, "make_hook": mk_cd4})
            specs.append({"id": f"FuseBurst__{fn}__w{int(w*100)}", "family": f"FuseBurst__{fn}", "feat": fn, "w": w, "make_hook": mk_all})

    for top_k, cd4_only, fnm in ((10, True, "SG_Top10_CD4"), (10, False, "SG_Top10_Burst"), (5, False, "SG_Top5_Burst")):
        mk_sg = _make_softgate(top_k, cd4_only)
        for w in WEIGHT_GRID:
            specs.append({"id": f"{fnm}__w{int(w*100)}", "family": fnm, "feat": f"Top{top_k}_SW2", "w": w, "make_hook": mk_sg})

    for rnm in ("Rel_20cm_Top10SW2", "Rel_AllBd_Top5SW2", "Rel_Union_CD4_Top5"):
        mk_r = _make_relay(rnm)
        for w in (0.15, 0.20, 0.25, 0.30):
            specs.append({"id": f"{rnm}__w{int(w*100)}", "family": rnm, "feat": "S2_BURST_COMP+SW2", "w": w, "make_hook": mk_r})

    return specs
