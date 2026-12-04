#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l44_common.py — Read-only adapter to L4.1/L4.3 & strictly causal T+1 09:25 context builder."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata  # noqa: F401

L44_DIR = Path(__file__).resolve().parent
L44_CACHE = L44_DIR / "_cache"
L44_CACHE.mkdir(parents=True, exist_ok=True)

L43_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l43_resonance_climax_and_clock_switches_20261204")
L41_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l41_spiral_resonance_sorting_exits_20261203")
W10_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203")
W8_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild")

for _p in (str(L43_DIR), str(L41_DIR), str(W10_DIR), str(W8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l41_common import pwl  # noqa: E402
from l43_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, FORBIDDEN_FWD_COLS,
    FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, MAINLINE_PQ, RES_CACHE, VAL_HI, VAL_LO,
    VLT_HI, VLT_LO, build_l43_ctx, calc_fee_rates, compute_cscv_pbo,
    compute_daily_max_nonclx_sc, compute_row_sw2_flags, load_gap_pct_only,
    load_l41_pool, load_px_hub, prepare_l41_extras, prepare_w10_features,
    rss_mb, score_l41_scheme, slice_d15_metrics,
)

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def _row_pct_rank(mat: np.ndarray) -> np.ndarray:
    T, K = mat.shape
    out = np.zeros((T, K), dtype=np.float32)
    if T > 1:
        out[1:] = pd.DataFrame(mat[1:]).rank(axis=1, pct=True, method="average").to_numpy(np.float32)
    return out


def _load_t4_sub(px: dict[str, Any], sub_names: list[str], cutoff: str) -> np.ndarray:
    cols = ["trade_date", "theme_layer", "theme_name", "score_track4_reflex", "score_track2_money"]
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(cols))
    assert not any(str(c).startswith("fwd_") for c in cols)
    mr = pd.read_parquet(MAINLINE_PQ, columns=cols, filters=[("trade_date", "<=", cutoff), ("theme_layer", "==", "SUB_THEME")])
    assert not any(str(c).startswith("fwd_") for c in mr.columns)
    T, KS = int(px["T"]), len(sub_names)
    sub_t4 = np.zeros((T, KS), dtype=np.float32)
    ti = mr["trade_date"].astype(str).map(px["d2i"]).fillna(-1).to_numpy(np.int32)
    ki = mr["theme_name"].astype(str).map({s: i for i, s in enumerate(sub_names)}).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (ki >= 0)
    sub_t4[ti[ok], ki[ok]] = np.nan_to_num(mr["score_track4_reflex"].to_numpy(np.float32), nan=0.0)[ok]
    return sub_t4


def build_l44_ctx(px: dict[str, Any], ctx43: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly causal T+1 09:25 SW2, SUB_THEME, and short-term market context."""
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"
    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    assert np.array_equal(npz["codes"].astype("<U6"), px["codes"].astype("<U6")), "codes mismatch"
    T, N = int(px["T"]), int(px["N"])
    stock_sw2 = npz["stock_sw2"][:T].astype(np.int16)
    sub_mask = npz["sub_mask"][:T].astype(np.uint64)
    sub_names = [str(x) for x in npz["sub_names"]]
    npz.close()

    K2, KS, unk_k = int(ctx43["K2"]), len(sub_names), int(ctx43["unk_k"])
    sub_t4 = _load_t4_sub(px, sub_names, cutoff)

    ht, st, ao, pac, bid = px["ht"], px["is_st"], px["ao"], px["pac"], px["board_id"]
    is_zt_close, is_yz_close = px["is_zt"], px["is_yizi"]
    valid = ht & (~st) & np.isfinite(ao) & (ao > 0) & np.isfinite(pac) & (pac > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(valid, ao / pac - 1.0, 0.0).astype(np.float64)
    op_zt = valid & np.where((bid >= 2)[None, :], op_ret >= 0.195, op_ret >= 0.096)

    zt_clean = ht & (~st) & is_zt_close
    streak = np.zeros((T, N), dtype=np.int16)
    streak[0] = zt_clean[0].astype(np.int16)
    for t in range(1, T):
        streak[t] = np.where(zt_clean[t], streak[t - 1] + 1, 0)

    sw2_open_mean = np.zeros((T, K2), dtype=np.float32)
    sw2_open_zt = np.zeros((T, K2), dtype=np.float32)
    sw2_zt_prem = np.zeros((T, K2), dtype=np.float32)
    sw2_zt_nuke = np.zeros((T, K2), dtype=np.float32)
    sw2_zt_pcnt = np.zeros((T, K2), dtype=np.float32)
    mkt_prem_all = np.zeros(T, dtype=np.float32)
    mkt_nuke_all = np.zeros(T, dtype=np.float32)
    mkt_prem_ny = np.zeros(T, dtype=np.float32)
    mkt_nuke_ny = np.zeros(T, dtype=np.float32)
    mkt_lb_prem = np.zeros(T, dtype=np.float32)
    mkt_lb_nuke = np.zeros(T, dtype=np.float32)

    for t in range(1, T):
        v = valid[t]
        sw_p = stock_sw2[t - 1]
        m_sw = v & (sw_p >= 0) & (sw_p != unk_k)
        if m_sw.any():
            kv = sw_p[m_sw]
            cnt = np.bincount(kv, minlength=K2)
            sw2_open_mean[t] = np.where(cnt >= 3, np.bincount(kv, weights=op_ret[t, m_sw], minlength=K2) / np.maximum(cnt, 1), 0.0)
            sw2_open_zt[t] = np.bincount(kv, weights=op_zt[t, m_sw].astype(np.float64), minlength=K2)

        pzt = zt_clean[t - 1] & v
        if pzt.any():
            r_all = op_ret[t, pzt]
            mkt_prem_all[t] = float(np.mean(r_all))
            mkt_nuke_all[t] = float(np.mean(r_all <= -0.05))
            mp_sw = pzt & (sw_p >= 0) & (sw_p != unk_k)
            if mp_sw.any():
                kp = sw_p[mp_sw]
                cp = np.bincount(kp, minlength=K2)
                sw2_zt_pcnt[t] = cp
                sw2_zt_prem[t] = np.where(cp > 0, np.bincount(kp, weights=op_ret[t, mp_sw], minlength=K2) / np.maximum(cp, 1), 0.0)
                sw2_zt_nuke[t] = np.bincount(kp, weights=(op_ret[t, mp_sw] <= -0.05).astype(np.float64), minlength=K2)
        pny = pzt & (~is_yz_close[t - 1])
        if pny.any():
            r_ny = op_ret[t, pny]
            mkt_prem_ny[t] = float(np.mean(r_ny))
            mkt_nuke_ny[t] = float(np.mean(r_ny <= -0.05))
        plb = (streak[t - 1] >= 2) & v
        if plb.any():
            r_lb = op_ret[t, plb]
            mkt_lb_prem[t] = float(np.mean(r_lb))
            mkt_lb_nuke[t] = float(np.mean(r_lb <= -0.05))

    sub_open_mean = np.zeros((T, KS), dtype=np.float32)
    sub_open_zt = np.zeros((T, KS), dtype=np.float32)
    sub_zt_prem = np.zeros((T, KS), dtype=np.float32)
    sub_zt_nuke = np.zeros((T, KS), dtype=np.float32)
    sub_zt_pcnt = np.zeros((T, KS), dtype=np.float32)
    pzt_full = np.zeros((T, N), dtype=bool)
    pzt_full[1:] = zt_clean[:-1] & valid[1:]
    nuke_full = np.zeros((T, N), dtype=bool)
    nuke_full[1:] = pzt_full[1:] & (op_ret[1:] <= -0.05)

    for s in range(KS):
        bit = np.uint64(1) << np.uint64(s)
        mem = (sub_mask[:-1] & bit) != 0
        ms = valid[1:] & mem
        cs = ms.sum(axis=1)
        sub_open_mean[1:, s] = np.where(cs >= 3, np.where(ms, op_ret[1:], 0.0).sum(axis=1) / np.maximum(cs, 1), 0.0)
        sub_open_zt[1:, s] = (ms & op_zt[1:]).sum(axis=1)
        mp = pzt_full[1:] & mem
        cp = mp.sum(axis=1)
        sub_zt_pcnt[1:, s] = cp
        sub_zt_prem[1:, s] = np.where(cp > 0, np.where(mp, op_ret[1:], 0.0).sum(axis=1) / np.maximum(cp, 1), 0.0)
        sub_zt_nuke[1:, s] = (nuke_full[1:] & mem).sum(axis=1)

    sw2_t4_prev = np.zeros_like(ctx43["t4"]); sw2_t4_prev[1:] = ctx43["t4"][:-1]
    sub_t4_prev = np.zeros_like(sub_t4); sub_t4_prev[1:] = sub_t4[:-1]

    return {
        "T": T, "K2": K2, "KS": KS, "unk_k": unk_k,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "sw2_t4": ctx43["t4"], "sw2_t2": ctx43["t2"],
        "mkt_has_strong_t4": ((ctx43["t4"] >= 60.0) & (ctx43["t2"] >= 55.0)).any(axis=1),
        "sw2_open_mean": sw2_open_mean, "sw2_open_zt": sw2_open_zt,
        "sw2_zt_prem": sw2_zt_prem, "sw2_zt_nuke": sw2_zt_nuke, "sw2_zt_pcnt": sw2_zt_pcnt,
        "sw2_op_rk": _row_pct_rank(sw2_open_mean), "sw2_zt_rk": _row_pct_rank(sw2_open_zt), "sw2_t4_rk": _row_pct_rank(sw2_t4_prev),
        "sub_open_mean": sub_open_mean, "sub_open_zt": sub_open_zt,
        "sub_zt_prem": sub_zt_prem, "sub_zt_nuke": sub_zt_nuke, "sub_zt_pcnt": sub_zt_pcnt,
        "sub_op_rk": _row_pct_rank(sub_open_mean), "sub_zt_rk": _row_pct_rank(sub_open_zt), "sub_t4_rk": _row_pct_rank(sub_t4_prev),
        "mkt_prem_all": mkt_prem_all, "mkt_nuke_all": mkt_nuke_all,
        "mkt_prem_ny": mkt_prem_ny, "mkt_nuke_ny": mkt_nuke_ny,
        "mkt_lb_prem": mkt_lb_prem, "mkt_lb_nuke": mkt_lb_nuke,
    }


def extract_row_0925_feats(df: pd.DataFrame, ctx44: dict[str, Any]) -> dict[str, Any]:
    """Pre-extract strictly causal row-level T close & T+1 09:25 features for df."""
    T, KS = int(ctx44["T"]), int(ctx44["KS"])
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = np.minimum(sig_ti + 1, T - 1)
    jj = df["j"].to_numpy(np.int32)
    sw_k = ctx44["stock_sw2"][sig_ti, jj]
    vk = (sw_k >= 0) & (sw_k != ctx44["unk_k"])
    sk_c = np.maximum(sw_k, 0)

    sm_row = ctx44["sub_mask"][sig_ti, jj]
    row_has_sub = sm_row > 0
    sub_masks = []
    row_sub_op_rk = np.zeros(len(df), dtype=np.float32)
    row_sub_ozt = np.zeros(len(df), dtype=np.float32)
    row_sub_pcnt_sum = np.zeros(len(df), dtype=np.float32)
    row_sub_prem_w = np.zeros(len(df), dtype=np.float32)
    for s in range(KS):
        ms = (sm_row & (np.uint64(1) << np.uint64(s))) != 0
        sub_masks.append(ms)
        if ms.any():
            et_m = ent_ti[ms]
            row_sub_op_rk[ms] = np.maximum(row_sub_op_rk[ms], ctx44["sub_op_rk"][et_m, s])
            row_sub_ozt[ms] = np.maximum(row_sub_ozt[ms], ctx44["sub_open_zt"][et_m, s])
            pc = ctx44["sub_zt_pcnt"][et_m, s]
            pr = ctx44["sub_zt_prem"][et_m, s]
            row_sub_pcnt_sum[ms] += pc
            row_sub_prem_w[ms] += pc * pr

    row_sw2_op_rk = np.where(vk, ctx44["sw2_op_rk"][ent_ti, sk_c], 0.0)
    row_sw2_ozt = np.where(vk, ctx44["sw2_open_zt"][ent_ti, sk_c], 0.0)
    row_sw2_prem = np.where(vk, ctx44["sw2_zt_prem"][ent_ti, sk_c], 0.0)
    row_sw2_pcnt = np.where(vk, ctx44["sw2_zt_pcnt"][ent_ti, sk_c], 0.0)
    row_sw2_nuke = np.where(vk, ctx44["sw2_zt_nuke"][ent_ti, sk_c], 0.0)

    sub_prem_avg = np.where(row_sub_pcnt_sum > 0, row_sub_prem_w / np.maximum(row_sub_pcnt_sum, 1.0), 0.0)
    has_any_p = (row_sw2_pcnt >= 1) | (row_sub_pcnt_sum >= 1)
    comb_prem = np.where(
        row_sub_pcnt_sum >= 1,
        np.maximum(np.where(row_sw2_pcnt >= 1, row_sw2_prem, -1.0), sub_prem_avg),
        row_sw2_prem,
    )

    return {
        "T": T, "KS": KS, "sig_ti": sig_ti, "ent_ti": ent_ti, "jj": jj,
        "vk": vk, "sk_c": sk_c, "row_has_sub": row_has_sub, "sub_masks": sub_masks,
        "row_sw2_t4": np.where(vk, ctx44["sw2_t4"][sig_ti, sk_c], 0.0),
        "row_sw2_t2": np.where(vk, ctx44["sw2_t2"][sig_ti, sk_c], 0.0),
        "row_sw2_op_rk": row_sw2_op_rk, "row_sw2_ozt": row_sw2_ozt,
        "row_sw2_prem": row_sw2_prem, "row_sw2_pcnt": row_sw2_pcnt, "row_sw2_nuke": row_sw2_nuke,
        "best_op_rk": np.maximum(row_sw2_op_rk, np.where(row_has_sub, row_sub_op_rk, 0.0)),
        "best_ozt": np.maximum(row_sw2_ozt, np.where(row_has_sub, row_sub_ozt, 0.0)),
        "has_any_p": has_any_p, "comb_prem": comb_prem,
        "mkt_prem_all": ctx44["mkt_prem_all"][ent_ti], "mkt_nuke_all": ctx44["mkt_nuke_all"][ent_ti],
        "mkt_prem_ny": ctx44["mkt_prem_ny"][ent_ti], "mkt_nuke_ny": ctx44["mkt_nuke_ny"][ent_ti],
    }


def compute_best_comp_rk(
    ctx44: dict[str, Any], rf: dict[str, Any], w_op: float = 0.40, w_zt: float = 0.30, w_t4: float = 0.30,
) -> np.ndarray:
    """Compute max(SW2, active SUB_THEME) composite 09:25 mainline percentile rank."""
    T, KS = int(ctx44["T"]), int(ctx44["KS"])
    sw2_rk = _row_pct_rank(w_op * ctx44["sw2_op_rk"] + w_zt * ctx44["sw2_zt_rk"] + w_t4 * ctx44["sw2_t4_rk"])
    sub_rk = _row_pct_rank(w_op * ctx44["sub_op_rk"] + w_zt * ctx44["sub_zt_rk"] + w_t4 * ctx44["sub_t4_rk"])
    ent_ti = rf["ent_ti"]
    r_sw2 = np.where(rf["vk"], sw2_rk[ent_ti, rf["sk_c"]], 0.0)
    r_sub = np.zeros(len(ent_ti), dtype=np.float32)
    for s in range(KS):
        ms = rf["sub_masks"][s]
        if ms.any():
            r_sub[ms] = np.maximum(r_sub[ms], sub_rk[ent_ti[ms], s])
    return np.maximum(r_sw2, np.where(rf["row_has_sub"], r_sub, 0.0))
