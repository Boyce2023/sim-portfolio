#!/usr/bin/env python3
"""Helper utilities and lazy low-RSS S2 factor loader for Exp 1 (S2 -> S1)."""
from __future__ import annotations

import gc
import sys
from typing import Callable

import numpy as np

from meeting_common import (
    S1_CD_DIR,
    S1_SEAL_DIR,
    S1_SUPP_DIR,
    S1_V4_DIR,
    S2_PILLAR_DIR,
    S2_W2B_CACHE,
    build_sw2_prosperity_panel,
    cs_rank01_row,
)

for _p in (S1_SEAL_DIR, S1_SUPP_DIR, S1_V4_DIR, S1_CD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import supp_engine as se  # noqa: E402
import step3b_v41_seal_trunc_and_redteam as s3b  # noqa: E402
import s1_v41_audit_helpers as H  # noqa: E402


def setup_s1_sealed_env(cutoff_date: str | None = None):
    """Load SuppEnv and apply exact sealed full_pit KillSwitch mask (matches s1_v41_audit_helpers L207)."""
    env = se.SuppEnv(cutoff_date=cutoff_date)
    by_tk = H.make_fast_by_ticker(env)
    bo_mut = env.buy_open.copy()
    cand_t, cand_j = H.collect_active_pairs(env, bo_mut)
    ks_eng = H.ks_mod.KillSwitchEngine()
    ks_ent = ks_eng.evaluate_pairs(
        [env.dates[t + 1] for t in cand_t],
        [env.tickers[j] for j in cand_j],
        mode="full_pit",
    )
    hk = ks_ent["hard_kill"].to_numpy(bool)
    for idx in np.flatnonzero(hk):
        bo_mut[cand_t[idx], cand_j[idx]] = False
    env.buy_open = bo_mut
    gc.collect()
    shc, buc = s3b.make_pair(
        s3b.W2B_SHIELD_AG, s3b.W2B_BURST_AG, s3b.COOP_BURST_AG, s3b.EP_W6_MA30, "W1_INJ195_NWP_SKIP"
    )
    return env, by_tk, ks_eng, shc, buc


class LazyRowFactor:
    """Lazy row-wise memoized (T, N) factor view computed strictly per queried day t (saves ~700 MB RSS)."""

    def __init__(self, row_fn: Callable[[int], np.ndarray]):
        self._row_fn = row_fn
        self._cache: dict[int, np.ndarray] = {}

    def __getitem__(self, key):
        if isinstance(key, tuple):
            t, idx = key
            arr = self._get(int(t))
            return arr[idx]
        return self._get(int(key))

    def _get(self, t: int) -> np.ndarray:
        arr = self._cache.get(t)
        if arr is None:
            arr = self._row_fn(t)
            self._cache[t] = arr
        return arr


def load_s2_neutral_factors_on_s1(env: se.SuppEnv, sw2_panel: dict, cutoff_date: str | None = None) -> dict:
    """
    Build lazy row-wise views of S2's 100%-neutral mainline-leader features on S1's (T, N) grid.
    Zero full-(T, N) float32 allocation; keeps peak RSS ~1.25 GB (strictly < 1.8 GB).
    """
    non_bj = env.is_non_bj
    m_sw2 = len(env.sw2_names)
    prosp_01 = sw2_panel["prosp_01"]
    sw2_rk_tbl = sw2_panel["sw2_rank"]

    mm_fwd = np.load(S2_PILLAR_DIR / "fwd_order.npy", mmap_mode="r")
    mm_pm = np.load(S2_PILLAR_DIR / "pm_fund.npy", mmap_mode="r")
    mm_swbr = np.load(S2_PILLAR_DIR / "sw_br.npy", mmap_mode="r")
    mm_cap = np.load(S2_PILLAR_DIR / "cap_ldr.npy", mmap_mode="r")
    mm_b2 = np.load(S2_W2B_CACHE / "b2_sw2_d1_lag_x_prevldr.npy", mmap_mode="r")
    mm_h3l = np.load(S2_PILLAR_DIR / "w2b_heat_3l.npy", mmap_mode="r")
    mm_ir = np.load(S2_PILLAR_DIR / "w2b_ir_anti.npy", mmap_mode="r")

    sig_cache: dict[int, np.ndarray] = {}

    def _sig_row(t: int) -> np.ndarray:
        v = sig_cache.get(t)
        if v is None:
            v = non_bj & (~env.is_st[t]) & (env.dl[t] >= 60) & (env.amt20_yi[t] >= 2.0)
            sig_cache[t] = v
        return v

    def _sw2_rank_row(t: int) -> np.ndarray:
        sl = env.sw_l2[t]
        out = np.full(env.N, 999, dtype=np.int16)
        ok = (sl >= 0) & (sl < m_sw2)
        if np.any(ok):
            oi = np.flatnonzero(ok)
            out[oi] = sw2_rk_tbl[t, sl[oi]]
        return out

    def _prosp_row(t: int) -> np.ndarray:
        sl = env.sw_l2[t]
        out = np.zeros(env.N, dtype=np.float32)
        ok = (sl >= 0) & (sl < m_sw2)
        if np.any(ok):
            oi = np.flatnonzero(ok)
            pr = prosp_01[t, sl[oi]]
            vm = _sig_row(t)[oi] & np.isfinite(pr)
            out[oi[vm]] = (pr[vm] - 0.5).astype(np.float32)
        return out

    def _rk_mm(mm):
        return LazyRowFactor(lambda t, m=mm: cs_rank01_row(m[t].astype(np.float32), _sig_row(t)))

    f_prosp = LazyRowFactor(_prosp_row)
    f_fwd = _rk_mm(mm_fwd)
    f_pm = _rk_mm(mm_pm)
    f_swbr = _rk_mm(mm_swbr)
    f_cap = _rk_mm(mm_cap)
    f_b2 = _rk_mm(mm_b2)
    f_h3l = _rk_mm(mm_h3l)
    f_ir = _rk_mm(mm_ir)

    f_swbr_ldr = LazyRowFactor(lambda t: (0.60 * f_swbr[t] + 0.40 * f_b2[t]).astype(np.float32))
    f_comp = LazyRowFactor(lambda t: (0.25 * f_prosp[t] + 0.25 * f_fwd[t] + 0.20 * f_pm[t] + 0.15 * f_swbr_ldr[t] + 0.15 * f_cap[t]).astype(np.float32))
    f_p21 = LazyRowFactor(lambda t: (0.65 * f_comp[t] + 0.20 * f_h3l[t] + 0.15 * f_ir[t]).astype(np.float32))

    return {
        "S2_SW2_PROSP": f_prosp,
        "S2_FWD_ORDER": f_fwd,
        "S2_PM_FUND": f_pm,
        "S2_SW_BR_LDR": f_swbr_ldr,
        "S2_BURST_COMP": f_comp,
        "S2_V4_PILLAR_21": f_p21,
        "S2_CAP_LDR": f_cap,
        "stock_sw2_rank": LazyRowFactor(_sw2_rank_row),
    }


def sim_burst_with_hook(
    env: se.SuppEnv,
    sh30: dict,
    bu_cfg: dict,
    bps: int = 30,
    hook_fn: Callable[[int, str, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    w_sh: float = 0.25,
    max_t: int | None = None,
) -> tuple[dict, dict]:
    """Run S1 Burst leg with optional custom candidate scoring hook without modifying upstream code."""
    bc, sc = se._cost_pair(bps)
    orig_get = env.get_supp_candidates
    orig_tr = None
    if max_t is not None and max_t + 1 < env.T:
        orig_tr = env.triggers["Ladder_S1_F616"].copy()
        m = orig_tr.copy()
        m[max_t + 1 :] = False
        env.triggers["Ladder_S1_F616"] = m

    def _wrapped(t, archetype, **kwargs):
        idx, vals = orig_get(t, archetype, **kwargs)
        if hook_fn is not None:
            return hook_fn(t, archetype, idx, vals)
        return idx, vals

    env._supp_cand_cache.clear()
    env.get_supp_candidates = _wrapped
    try:
        kw_bu = dict(bu_cfg)
        kw_bu["trigger_name"] = kw_bu.pop("trigger", "Ladder_S1_F616")
        bu = se.simulate_supp(env, gap_lo=-0.025, gap_hi=0.055, buy_cost=bc, sell_cost=sc, **kw_bu)
        bl = s3b.build_blend_sim(env, sh30, bu, w_sh, False)
        return bu, bl
    finally:
        env.get_supp_candidates = orig_get
        env._supp_cand_cache.clear()
        if orig_tr is not None:
            env.triggers["Ladder_S1_F616"] = orig_tr
