#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part5_common.py
Memory-lean read-only environment loader, causal SW2 metrics, soft-score builders,
fast single-slot simulator, and compliance helpers for V3 Part 5 S2 Overhaul.
Zero financials, zero valuation, local mmap + SQLite mode=ro only, Peak RSS < 1.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
V2_ROOT = THIS_DIR.parent
for _p in (
    str(THIS_DIR),
    str(V2_ROOT / "v3_part2_ranking_instgap_opt"),
    str(V2_ROOT / "s2_rotation_card_v21"),
    str(V2_ROOT / "s2_rotation_card"),
    str(V2_ROOT.parent / "astock_beta_v1/common"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _part2_common as cm  # noqa: E402
import s2_v2_engine as s2e  # noqa: E402
import s2_v21_cache as c21  # noqa: E402
import s2_v21_engine as e21  # noqa: E402

OUT_DIR = THIS_DIR
CACHE_NF_FULL = cm.CACHE_NF_FULL
CACHE_NF_TRUNC = cm.SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
S2_EXTRA_FULL = cm.S2_V2_DIR / "_cache_v2_extra"

S2_RULE_COLS = list(e21.RULE_ORDER)


def load_s2_part5_env(base_cdir: Path, extra_cdir: Path, cutoff_date: str) -> dict:
    """Load V2.1 causal env plus strictly causal daily SW2 sector metrics (t <= cutoff_date)."""
    env = c21.load_s2_v21_env(base_cdir, extra_cdir, cutoff_date=cutoff_date)
    T, N = env["T"], env["N"]
    K2, unk2 = env["K2"], env["unk2"]
    sl = slice(env["i0"], env["i_end"])

    r5_mm = np.load(base_cdir / "r5.npy", mmap_mode="r")
    tr_mm = np.load(base_cdir / "tradable_T.npy", mmap_mode="r")
    st_mm = np.load(base_cdir / "is_st.npy", mmap_mode="r")
    sw2_d20_mm = np.load(base_cdir / "f_sw2_desoe_20d.npy", mmap_mode="r")

    r5_sl = r5_mm[sl]
    tr_sl = tr_mm[sl]
    st_sl = st_mm[sl]
    d20_sl = sw2_d20_mm[sl]

    ht = env["ht"]
    sw2 = env["sw2"]
    amt_y = env["amt_y"]
    a20 = env["a20"]
    r1 = env["r1"]
    r20 = env["r20"]
    ac = env["ac"]
    ma20 = env["ma20"]
    is_bj = env["is_bj"]
    sw2_el = env["sw2_el"]
    k_streak = env["k_streak"]
    k2_inst3 = env["k2_inst3_t1"]
    sw2_d5 = env["sw2_d5"]

    k2_cnt = np.zeros((T, K2), dtype=np.int16)
    k2_lcnt = np.zeros((T, K2), dtype=np.int16)
    k2_sh = np.zeros((T, K2), dtype=np.float32)
    k2_r1 = np.zeros((T, K2), dtype=np.float64)
    k2_ew_r5 = np.full((T, K2), np.nan, dtype=np.float32)
    k2_ew_r20 = np.full((T, K2), np.nan, dtype=np.float32)
    k2_t5_r20 = np.full((T, K2), np.nan, dtype=np.float32)
    k2_el_mat = np.full((T, K2), np.nan, dtype=np.float32)
    k2_pab20 = np.full((T, K2), np.nan, dtype=np.float32)
    k2_d5 = np.full((T, K2), np.nan, dtype=np.float32)
    k2_d20 = np.full((T, K2), np.nan, dtype=np.float32)

    for t in range(T):
        ok_base = np.asarray(ht[t], bool) & np.asarray(tr_sl[t], bool) & (~np.asarray(st_sl[t], bool)) & (~is_bj)
        g2t = np.asarray(sw2[t], np.int32)
        m2 = ok_base & (g2t >= 0) & (g2t < K2) & (g2t != unk2)
        if not m2.any():
            continue
        ga = np.nan_to_num(np.asarray(amt_y[t], np.float64), nan=0.0)
        tot_amt = float(ga[ok_base].sum())
        r1_t = np.asarray(r1[t], np.float64)
        r5_t = np.asarray(r5_sl[t], np.float64)
        r20_t = np.asarray(r20[t], np.float64)
        a20_t = np.asarray(a20[t], np.float64)
        ac_t = np.asarray(ac[t], np.float64)
        m20_t = np.asarray(ma20[t], np.float64)
        el_t = np.asarray(sw2_el[t], np.float64)
        d5_t = np.asarray(sw2_d5[t], np.float64)
        d20_t = np.asarray(d20_sl[t], np.float64)

        for ki in range(K2):
            if ki == unk2:
                continue
            js = np.flatnonzero(m2 & (g2t == ki))
            cnt = len(js)
            if cnt == 0:
                continue
            k2_cnt[t, ki] = cnt
            k2_lcnt[t, ki] = int(np.sum(np.isfinite(a20_t[js]) & (a20_t[js] >= 2.0)))
            if tot_amt > 1.0:
                k2_sh[t, ki] = float(ga[js].sum() / tot_amt)

            v_r1 = r1_t[js][np.isfinite(r1_t[js])]
            if len(v_r1):
                k2_r1[t, ki] = float(np.mean(v_r1))
            v_r5 = r5_t[js][np.isfinite(r5_t[js])]
            if len(v_r5):
                k2_ew_r5[t, ki] = float(np.mean(v_r5))
            v_r20 = r20_t[js][np.isfinite(r20_t[js])]
            if len(v_r20):
                k2_ew_r20[t, ki] = float(np.mean(v_r20))
            v_el = el_t[js][np.isfinite(el_t[js])]
            if len(v_el):
                k2_el_mat[t, ki] = float(np.mean(v_el))
            v_d5 = d5_t[js][np.isfinite(d5_t[js])]
            if len(v_d5):
                k2_d5[t, ki] = float(np.mean(v_d5))
            v_d20 = d20_t[js][np.isfinite(d20_t[js])]
            if len(v_d20):
                k2_d20[t, ki] = float(np.mean(v_d20))
            ab_m = np.isfinite(ac_t[js]) & np.isfinite(m20_t[js]) & (m20_t[js] > 0)
            if ab_m.any():
                k2_pab20[t, ki] = float(np.mean(ac_t[js][ab_m] > m20_t[js][ab_m]))

            # Top-5 by amt20_yi in SW2 (including top1..3 leaders, no exclusion!)
            a20_j = np.nan_to_num(a20_t[js], nan=-1.0)
            ord_a = js[np.argsort(-a20_j, kind="mergesort")]
            top5 = ord_a[:min(5, len(ord_a))]
            vt5 = r20_t[top5][np.isfinite(r20_t[top5])]
            if len(vt5):
                k2_t5_r20[t, ki] = float(np.mean(vt5))

    for m in (r5_mm, tr_mm, st_mm, sw2_d20_mm):
        cm.close_mm(m)
    del r5_sl, tr_sl, st_sl, d20_sl, r5_mm, tr_mm, st_mm, sw2_d20_mm

    k2_sh5 = pd.DataFrame(k2_sh).rolling(5, min_periods=3).mean().to_numpy(np.float32)
    k2_sh_ma20 = pd.DataFrame(k2_sh).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        k2_sh_ratio = np.where(np.isfinite(k2_sh_ma20) & (k2_sh_ma20 > 1e-6), k2_sh5 / k2_sh_ma20, 1.0).astype(np.float32)

    k2_idx = np.cumprod(1.0 + np.clip(k2_r1, -0.15, 0.15), axis=0)
    k2_hi40 = pd.DataFrame(k2_idx).rolling(40, min_periods=1).max().to_numpy()
    k2_dd40 = (k2_idx / np.maximum(k2_hi40, 1e-6) - 1.0).astype(np.float32)
    k2_dd40_min10 = pd.DataFrame(k2_dd40).rolling(10, min_periods=1).min().to_numpy(np.float32)
    k2_ew_r3 = np.zeros_like(k2_idx, dtype=np.float32)
    k2_ew_r3[3:] = (k2_idx[3:] / k2_idx[:-3] - 1.0).astype(np.float32)

    k2_el_adj = (k2_el_mat - 0.10 * np.minimum(k_streak, 5.0)).astype(np.float32)
    k2_rk_native = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_native_cap = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_t5_r20 = np.full((T, K2), 999, dtype=np.int16)
    k2_rk_t5_r20_n5 = np.full((T, K2), 999, dtype=np.int16)

    for t in range(T):
        ok3 = (k2_cnt[t] >= 3) & np.isfinite(k2_el_adj[t])
        ks = np.flatnonzero(ok3)
        if len(ks):
            for rk, ki in enumerate(ks[np.argsort(-k2_el_adj[t, ks], kind="mergesort")], 1):
                k2_rk_native[t, ki] = rk

        ok_cap = ok3 & (k2_sh5[t] >= 0.015) & (k2_lcnt[t] >= 8)
        ks_c = np.flatnonzero(ok_cap)
        if len(ks_c):
            for rk, ki in enumerate(ks_c[np.argsort(-k2_el_adj[t, ks_c], kind="mergesort")], 1):
                k2_rk_native_cap[t, ki] = rk

        ok_t5 = (k2_cnt[t] >= 3) & np.isfinite(k2_t5_r20[t])
        ks_t5 = np.flatnonzero(ok_t5)
        if len(ks_t5):
            for rk, ki in enumerate(ks_t5[np.argsort(-k2_t5_r20[t, ks_t5], kind="mergesort")], 1):
                k2_rk_t5_r20[t, ki] = rk

        ok_t5n = (k2_lcnt[t] >= 5) & np.isfinite(k2_t5_r20[t])
        ks_t5n = np.flatnonzero(ok_t5n)
        if len(ks_t5n):
            for rk, ki in enumerate(ks_t5n[np.argsort(-k2_t5_r20[t, ks_t5n], kind="mergesort")], 1):
                k2_rk_t5_r20_n5[t, ki] = rk

    env.update({
        "k2_cnt": k2_cnt,
        "k2_lcnt_exact": k2_lcnt,
        "k2_sh": k2_sh,
        "k2_sh5_exact": k2_sh5,
        "k2_sh_ma20": k2_sh_ma20,
        "k2_sh_ratio": k2_sh_ratio,
        "k2_dd40": k2_dd40,
        "k2_dd40_min10": k2_dd40_min10,
        "k2_ew_r3": k2_ew_r3,
        "k2_ew_r5": k2_ew_r5,
        "k2_ew_r20": k2_ew_r20,
        "k2_t5_r20": k2_t5_r20,
        "k2_el_mat": k2_el_mat,
        "k2_el_adj": k2_el_adj,
        "k2_pab20": k2_pab20,
        "k2_d5": k2_d5,
        "k2_d20": k2_d20,
        "k2_rk_native": k2_rk_native,
        "k2_rk_native_cap": k2_rk_native_cap,
        "k2_rk_t5_r20": k2_rk_t5_r20,
        "k2_rk_t5_r20_n5": k2_rk_t5_r20_n5,
        "k2_inst3": k2_inst3,
    })
    gc.collect()
    return env


def build_hard_masks(env: dict) -> dict[str, np.ndarray]:
    """Compute baseline V2.1 hard gates separately so we can audit & ablate each stage cleanly."""
    T, N = env["T"], env["N"]
    ac, ma20, ma60 = env["ac"], env["ma20"], env["ma60"]
    p180, dd60, dd120, r1, r3 = env["pos180"], env["dd60"], env["dd120"], env["r1"], env["r3"]

    cand_a = (ac > ma20) & np.isfinite(p180) & (p180 >= 0.45) & (p180 <= 0.90)
    cand_b = (
        (ma20 < ma60) & ((dd60 <= -0.20) | (dd120 <= -0.30))
        & ((r1 >= 0.03) | (r3 >= 0.04)) & (env["amtr20"] >= 1.2) & (p180 < 0.65)
    )
    elig = env["elig"]
    stock_hard = elig & (cand_a | cand_b)

    sec_cap = (env["sw1_sh5"] >= 0.05) & (env["sw2_sh5"] >= 0.015) & (env["sw2_lcnt"] >= 8.0)
    K2, unk2 = env["K2"], env["unk2"]
    rot_ok = np.ones((T, N), dtype=bool)
    sw2 = env["sw2"]
    for t in range(T):
        if not env["mkt_rot"][t]:
            g2t = sw2[t]
            ok2 = (g2t >= 0) & (g2t < K2) & (g2t != unk2)
            rm = np.zeros(N, dtype=bool)
            rm[ok2] = env["k2_rot_base"][t, g2t[ok2]]
            rot_ok[t] = rm

    fnl_v21, _, _ = s2e.build_funnel(env, e21.K1_TOP, e21.K2_TOP, use_rot_gate=True)
    return {
        "elig": elig,
        "cand_a": cand_a,
        "cand_b": cand_b,
        "stock_hard": stock_hard,
        "sec_cap": sec_cap,
        "rot_ok": rot_ok,
        "sec_cap_rot": sec_cap & rot_ok,
        "fnl_v21": fnl_v21,
    }


def build_fnl_no_stock_hard(env: dict) -> np.ndarray:
    """Build V2.1 sector funnel (sec_cap + rot_gate + K1=3 -> K2=3) WITHOUT cand_a | cand_b stock filter."""
    T, N = env["T"], env["N"]
    K1, K2, unk1, unk2 = env["K1"], env["K2"], env["unk1"], env["unk2"]
    sw1_m, sw2_m = env["sw1"], env["sw2"]
    cand = env["elig"]
    fnl = np.zeros((T, N), dtype=bool)
    for t in range(T):
        ok = cand[t] & (env["sw1_sh5"][t] >= 0.05) & (env["sw2_sh5"][t] >= 0.015) & (env["sw2_lcnt"][t] >= 8.0)
        if not env["mkt_rot"][t]:
            g2t = sw2_m[t]
            ok2 = (g2t >= 0) & (g2t < K2) & (g2t != unk2)
            rm = np.zeros(N, dtype=bool)
            rm[ok2] = env["k2_rot_base"][t, g2t[ok2]]
            ok &= rm
        if not ok.any():
            continue
        g1t = sw1_m[t]
        s1_sc = {
            int(g1): float(np.nanmean(env["sw1_el"][t, ok & (g1t == g1)]))
            for g1 in np.unique(g1t[ok])
            if 0 <= g1 < K1 and g1 != unk1 and (ok & (g1t == g1)).sum() >= 2
        }
        top1 = [k for k, _ in sorted(s1_sc.items(), key=lambda x: -x[1])[:e21.K1_TOP]]
        if not top1:
            continue
        ms1 = ok & np.isin(g1t, top1)
        g2t = sw2_m[t]
        s2_sc = {
            int(g2): float(np.nanmean(env["sw2_el"][t, ms1 & (g2t == g2)])) - 0.10 * min(float(env["k_streak"][t, g2]), 5.0)
            for g2 in np.unique(g2t[ms1])
            if 0 <= g2 < K2 and g2 != unk2
        }
        top2 = [k for k, _ in sorted(s2_sc.items(), key=lambda x: -x[1])[:e21.K2_TOP]]
        if top2:
            fnl[t] = ms1 & np.isin(g2t, top2)
    return fnl


def extract_elig_day_dfs(env: dict, masks: dict[str, np.ndarray], include_all_g1c: bool = True) -> dict[int, pd.DataFrame]:
    """
    Extract all env['elig'] stocks on active signal days by streaming ONE file at a time
    and computing R1..R12 per day directly in-memory so Peak RSS stays < 1.0 GB.
    """
    T, N = env["T"], env["N"]
    K2, unk2 = env["K2"], env["unk2"]
    active_ts = [int(t) for t in (np.flatnonzero(env["g1c"]) if include_all_g1c else np.flatnonzero(env["g1c"] & env["rebound_ok"])) if int(t) + 1 < T]

    # Step 1: Collect base arrays from env already loaded
    day_cols: dict[int, dict[str, np.ndarray]] = {}
    for ts in active_ts:
        cjs = np.flatnonzero(masks["elig"][ts])
        if len(cjs) == 0:
            continue
        g2 = np.asarray(env["sw2"][ts, cjs], dtype=np.int32)
        ok2 = (g2 >= 0) & (g2 < K2) & (g2 != unk2)

        def _k2_map(arr_k2: np.ndarray, default_val: float = np.nan) -> np.ndarray:
            out = np.full(len(cjs), default_val, dtype=np.float32)
            out[ok2] = arr_k2[ts, g2[ok2]]
            return out

        def _k2_map_int(arr_k2: np.ndarray, default_val: int = 999) -> np.ndarray:
            out = np.full(len(cjs), default_val, dtype=np.int16)
            out[ok2] = arr_k2[ts, g2[ok2]]
            return out

        ac_v = np.asarray(env["ac"][ts, cjs], np.float32)
        m20_v = np.asarray(env["ma20"][ts, cjs], np.float32)
        m60_v = np.asarray(env["ma60"][ts, cjs], np.float32)
        p18_v = np.asarray(env["pos180"][ts, cjs], np.float32)
        dd60_v = np.asarray(env["dd60"][ts, cjs], np.float32)
        dd120_v = np.asarray(env["dd120"][ts, cjs], np.float32)
        hl_v = np.asarray(env["h_lead"][ts, cjs], np.float32)

        secA = np.zeros(len(cjs), dtype=bool); secA[ok2] = env["k2_scenA"][ts, g2[ok2]]
        secB = np.zeros(len(cjs), dtype=bool); secB[ok2] = env["k2_scenB"][ts, g2[ok2]]

        day_cols[ts] = {
            "j": cjs.astype(np.int32),
            "sw2_id": g2,
            "in_stock_hard": masks["stock_hard"][ts, cjs],
            "in_sec_cap": masks["sec_cap"][ts, cjs],
            "in_rot_ok": masks["rot_ok"][ts, cjs],
            "in_fnl_v21": masks["fnl_v21"][ts, cjs],
            "ac_gt_ma20": np.asarray(ac_v > m20_v, bool),
            "ma20_lt_ma60": np.asarray(m20_v < m60_v, bool),
            "pos180": p18_v,
            "dd60": dd60_v,
            "dd120": dd120_v,
            "r1": np.asarray(env["r1"][ts, cjs], np.float32),
            "r3": np.asarray(env["r3"][ts, cjs], np.float32),
            "r20": np.asarray(env["r20"][ts, cjs], np.float32),
            "sw2_r1": np.asarray(env["sw2_r1"][ts, cjs], np.float32),
            "amtr20": np.asarray(env["amtr20"][ts, cjs], np.float32),
            "upsh1": np.asarray(env["upsh1"][ts, cjs], np.float32),
            "amt20_yi": np.asarray(env["a20"][ts, cjs], np.float32),
            "sw2_el": np.asarray(env["sw2_el"][ts, cjs], np.float32),
            "h_lead": hl_v,
            "sw2_streak": np.asarray(env["sw2_streak"][ts, cjs], np.float32),
            "sw2_sh5": np.asarray(env["sw2_sh5"][ts, cjs], np.float32),
            "sw2_d5": np.asarray(env["sw2_d5"][ts, cjs], np.float32),
            "sw2_zt5": np.asarray(env["sw2_zt5"][ts, cjs], np.float32),
            "xq_5v60": np.asarray(env["xq_5v60"][ts, cjs], np.float32),
            "is_20cm": np.asarray(env["is_20cm"][cjs], bool),
            "_secA": secA,
            "_secB": secB,
            "k2_rk_native": _k2_map_int(env["k2_rk_native"]),
            "k2_rk_native_cap": _k2_map_int(env["k2_rk_native_cap"]),
            "k2_rk_t5_r20": _k2_map_int(env["k2_rk_t5_r20"]),
            "k2_rk_t5_r20_n5": _k2_map_int(env["k2_rk_t5_r20_n5"]),
            "k2_el_adj": _k2_map(env["k2_el_adj"]),
            "k2_t5_r20": _k2_map(env["k2_t5_r20"]),
            "k2_ew_r3": _k2_map(env["k2_ew_r3"]),
            "k2_ew_r5": _k2_map(env["k2_ew_r5"]),
            "k2_ew_r20": _k2_map(env["k2_ew_r20"]),
            "k2_dd40": _k2_map(env["k2_dd40"]),
            "k2_dd40_min10": _k2_map(env["k2_dd40_min10"]),
            "k2_sh_ratio": _k2_map(env["k2_sh_ratio"], 1.0),
            "k2_pab20": _k2_map(env["k2_pab20"]),
            "k2_d20": _k2_map(env["k2_d20"]),
            "k2_cnt": _k2_map_int(env["k2_cnt"], 0),
            "k2_lcnt": _k2_map_int(env["k2_lcnt_exact"], 0),
        }

    # Step 2: Stream one extra npy file at a time (immediately releasing mmap!)
    extra_specs = [
        ("brk180", "brk180_raw.npy", True),
        ("amt20v60", "amt20v60.npy", False),
        ("br_fc", "br_fc_30d.npy", True),
        ("br_acc", "f_br_cov_accel.npy", False),
        ("fh_sq", "f_fh_sweet_qoq.npy", False),
        ("pm_nf", "f_pm_newface_anti_old.npy", False),
        ("rk_wave", "rk_wave_tier_w25.npy", True),
        ("rk_20cm", "rk_20cm_elastic.npy", True),
        ("xq_rk", "rk_xq_surge.npy", True),
        ("gb_rk", "rk_gb_euph.npy", True),
        ("lh_rk", "rk_lhb_lhasa_20d.npy", True),
        ("hmz", "f_heat_mainline_z120.npy", False),
        ("pm_prev4q", "pm_prev4q_max.npy", False),
        ("fh_cnt", "fh_cnt.npy", False),
        ("in_r60", "f_intra_sw2_r60.npy", False),
        ("in_r3", "f_intra_sw2_r3.npy", False),
        ("sw2_dd60", "f_sw2_dd60.npy", False),
        ("sw2_lcnt_f", "f_sw2_liq_cnt.npy", False),
    ]
    for col_nm, fn, is_ex in extra_specs:
        with s2e._stream_npy(env, fn, is_extra=is_ex) as mm:
            for ts, dc in day_cols.items():
                dc[col_nm] = np.asarray(mm[ts, dc["j"]], np.float32)

    # Step 3: Compute exact V2.1 discrete rules per day (bit-exact with s2_v21_engine)
    day_dfs: dict[int, pd.DataFrame] = {}
    for ts, dc in day_cols.items():
        n_c = len(dc["j"])
        ab20 = dc["ac_gt_ma20"]
        p180 = dc["pos180"]
        hl = dc["h_lead"]

        sA_f = (
            ab20 & np.isfinite(p180) & (p180 >= 0.48) & (p180 <= 0.90)
            & (dc["_secA"] | (dc["in_r60"] >= 0.70) | (dc["sw2_dd60"] <= -0.04))
        )
        b_inst = (dc["fh_sq"] >= 0.60) | (dc["pm_nf"] >= 1.0) | (dc["br_fc"] >= 1) | (hl >= 0.25)
        sB_f = (
            (~sA_f) & dc["ma20_lt_ma60"] & ((dc["dd60"] <= -0.20) | (dc["dd120"] <= -0.30))
            & (dc["pm_prev4q"] <= 2) & (dc["fh_cnt"] <= 60)
            & (dc["_secB"] | (dc["in_r3"] >= 0.65)) & b_inst
        )

        # R1..R12 exact
        r1_pt = np.zeros(n_c, dtype=np.int8)
        r1_pt[ab20 & (p180 >= 0.45) & (p180 < 0.55)] = 4
        r1_pt[ab20 & (p180 >= 0.55) & (p180 <= 0.88)] = 8
        r1_pt[p180 > 0.92] = -6
        r1_pt[sB_f] = 5

        r2_pt = np.zeros(n_c, dtype=np.int8)
        r2_pt[dc["brk180"] >= 0.86] = 3
        r2_pt[dc["brk180"] >= 0.92] = 6
        r2_pt[dc["amt20v60"] >= 1.55] += 4

        outp = dc["r1"] - dc["sw2_r1"]
        amtr = dc["amtr20"]
        r3_pt = np.zeros(n_c, dtype=np.int8)
        r3_pt[(dc["r1"] >= 0.02) & (outp >= 0.01) & (amtr >= 1.1)] = 3
        r3_pt[(dc["r1"] >= 0.04) & (outp >= 0.015) & (amtr >= 1.2)] = 6
        r3_pt[dc["is_20cm"] & (dc["r1"] >= 0.06) & (amtr >= 1.3)] = 10

        r4_pt = np.zeros(n_c, dtype=np.int8)
        r4_pt[np.isfinite(dc["br_acc"]) & (dc["br_acc"] >= 1.5)] = 4
        r4_pt[dc["br_fc"] >= 1] = 8
        r4_pt[dc["br_fc"] >= 2] = 12

        r5_pt = np.zeros(n_c, dtype=np.int8)
        r5_pt[dc["fh_sq"] >= 0.50] = 2
        r5_pt[dc["fh_sq"] >= 0.78] = 6
        r5_pt[dc["fh_sq"] >= 0.95] = 10
        r5_pt[dc["pm_nf"] >= 1.0] += 4

        r6_pt = np.zeros(n_c, dtype=np.int8)
        r6_pt[dc["sw2_lcnt_f"] >= 132] = 4
        r6_pt[dc["sw2_lcnt_f"] >= 185] = 8
        r6_pt[(dc["sw2_dd60"] <= -0.05) & (dc["sw2_d5"] >= 0.65)] += 5

        r7_pt = np.zeros(n_c, dtype=np.int8)
        fin_h = np.isfinite(hl)
        r7_pt[fin_h & (hl < 0.0)] = -4
        r7_pt[fin_h & (hl < -0.50)] = -8
        r7_pt[fin_h & (hl >= 0.30)] = 5
        r7_pt[fin_h & (hl >= 0.90)] = 8
        mw = dc["rk_wave"] >= 0.90
        r7_pt[(~mw) & (dc["rk_20cm"] >= 0.90)] += 4
        r7_pt[mw] += 5

        r8_pt = np.zeros(n_c, dtype=np.int8)
        r8_pt[sA_f] = 6
        r8_pt[sB_f] = 4

        xq, gb = dc["xq_rk"], dc["gb_rk"]
        r9_pt = np.zeros(n_c, dtype=np.int8)
        r9_pt[np.isfinite(xq) & (xq >= 0.4900)] = -6
        r9_pt[(np.isfinite(xq) & (xq >= 0.4929)) | (dc["xq_5v60"] > 0.0)] = -14
        d_gb = np.zeros(n_c, dtype=np.int8)
        d_gb[np.isfinite(gb) & (gb >= 0.789)] = -5
        d_gb[np.isfinite(gb) & (gb >= 0.869)] = -10
        r9_pt = (r9_pt + d_gb).astype(np.int8)

        lh = dc["lh_rk"]
        r10_pt = np.zeros(n_c, dtype=np.int8)
        r10_pt[np.isfinite(lh) & (lh >= 0.468)] = -5
        r10_pt[np.isfinite(lh) & (lh >= 0.882)] = -10
        r10_pt[(p180 >= 0.70) & (amtr >= 2.2) & (dc["upsh1"] >= 0.35) & (dc["r1"] < 0)] += -14

        stk = dc["sw2_streak"]
        r11_pt = np.zeros(n_c, dtype=np.int8)
        r11_pt[stk >= 1] = -6
        r11_pt[stk >= 3] = -12
        r11_pt[dc["sw2_sh5"] >= 0.052] += -5
        r11_pt[dc["sw2_zt5"] >= 0.035] += -4
        d_hm = np.zeros(n_c, dtype=np.int8)
        d_hm[dc["hmz"] >= 2.5] = -4
        d_hm[dc["hmz"] >= 3.5] = -8
        r11_pt = (r11_pt + d_hm).astype(np.int8)

        r12_pt = np.zeros(n_c, dtype=np.int8)
        r12_pt[(dc["pm_prev4q"] >= 2) | (dc["fh_cnt"] >= 150)] = -4
        r12_pt[(dc["pm_prev4q"] >= 3) | (dc["fh_cnt"] >= 265)] = -10

        dc.pop("_secA"); dc.pop("_secB")
        for drop_k in ("dd60", "dd120", "r3", "sw2_r1", "in_r60", "in_r3", "sw2_dd60", "sw2_lcnt_f", "br_fc", "br_acc", "fh_sq", "pm_nf", "hmz", "xq_5v60", "k2_pab20", "k2_d20", "k2_cnt", "k2_lcnt", "ma20_lt_ma60", "is_20cm"):
            dc.pop(drop_k, None)
        dc["sA_f"] = sA_f
        dc["sB_f"] = sB_f
        dc["R1_cycle"] = r1_pt
        dc["R2_brk_vol"] = r2_pt
        dc["R3_ignite"] = r3_pt
        dc["R4_broker"] = r4_pt
        dc["R5_fund"] = r5_pt
        dc["R6_sw2_cap_turn"] = r6_pt
        dc["R7_inst_theme"] = r7_pt
        dc["R8_scen_tag"] = r8_pt
        dc["R9_xq_gb"] = r9_pt
        dc["R10_lhb_climax"] = r10_pt
        dc["R11_sec_heat"] = r11_pt
        dc["R12_pm_crowd"] = r12_pt
        dc["score_v21"] = (
            e21.BASE_SCORE
            + r1_pt.astype(np.int16) + r2_pt + r3_pt + r4_pt + r5_pt + r6_pt
            + r7_pt + r8_pt + r9_pt + r10_pt + r11_pt + r12_pt
        )
        dc["tie_v21"] = (dc["sw2_el"] + 0.1 * np.clip(np.nan_to_num(hl, nan=0.0), -1.0, 2.0)).astype(np.float32)
        day_dfs[ts] = pd.DataFrame(dc)

    del day_cols
    gc.collect()
    return day_dfs


def trim_env_for_sim(env: dict) -> None:
    """Release heavy SW matrices in env that are no longer needed once day_dfs are extracted."""
    for k in (
        "sw1_sh5", "sw2_sh5", "sw2_lcnt", "sw2_r1", "sw2_streak", "sw2_el", "h_lead",
        "sw2_inst_lead3_t1", "k2_scenA", "k2_scenB", "k2_rot_base", "sw2_d5", "sw2_zt5",
        "pos180", "dd120", "dd60", "r3", "ma60", "pool_a", "k2_cnt", "k2_lcnt_exact",
        "k2_sh", "k2_sh5_exact", "k2_sh_ma20", "k2_sh_ratio", "k2_dd40", "k2_dd40_min10",
        "k2_ew_r3", "k2_ew_r5", "k2_ew_r20", "k2_t5_r20", "k2_el_mat", "k2_el_adj",
        "k2_pab20", "k2_d5", "k2_d20", "k2_rk_native", "k2_rk_native_cap", "k2_rk_t5_r20",
        "k2_rk_t5_r20_n5", "k2_inst3", "k_streak", "is_bj",
    ):
        env.pop(k, None)
    gc.collect()


def score_and_filter_day(
    df: pd.DataFrame,
    rebound_on: bool,
    cfg: str,
    params: dict | None = None,
) -> pd.DataFrame:
    """Apply F0..F7 gate + scoring architecture to one day's DataFrame."""
    if df.empty:
        return df
    p = params or {}
    keep = np.ones(len(df), dtype=bool)
    sc = df["score_v21"].to_numpy(dtype=np.int32).copy()
    tie = df["tie_v21"].to_numpy(dtype=np.float32).copy()

    use_rot_gate = bool(p.get("use_rot_gate", True))
    if use_rot_gate and not rebound_on:
        return df.iloc[0:0]

    ab20 = df["ac_gt_ma20"].to_numpy(dtype=bool)
    sA = df["sA_f"].to_numpy(dtype=bool)
    sB = df["sB_f"].to_numpy(dtype=bool)
    p180 = df["pos180"].to_numpy(dtype=np.float32)
    rk_nat = df["k2_rk_native"].to_numpy(dtype=np.int16)
    rk_nat_cap = df["k2_rk_native_cap"].to_numpy(dtype=np.int16)
    rk_t5 = df["k2_rk_t5_r20"].to_numpy(dtype=np.int16)
    rk_t5n5 = df["k2_rk_t5_r20_n5"].to_numpy(dtype=np.int16)
    hl = df["h_lead"].to_numpy(dtype=np.float32)
    hl_pos = np.isfinite(hl) & (hl >= 0.0)
    stk = df["sw2_streak"].to_numpy(dtype=np.float32)
    k_r20 = df["k2_ew_r20"].to_numpy(dtype=np.float32)
    k_r5 = df["k2_ew_r5"].to_numpy(dtype=np.float32)
    k_r3 = df["k2_ew_r3"].to_numpy(dtype=np.float32)
    k_dd40 = df["k2_dd40_min10"].to_numpy(dtype=np.float32)
    k_shr = df["k2_sh_ratio"].to_numpy(dtype=np.float32)
    k_d5 = df["sw2_d5"].to_numpy(dtype=np.float32)

    if cfg == "F0_V21":
        keep = df["in_fnl_v21"].to_numpy(dtype=bool)

    elif cfg == "F1_STOCK_SOFT_0":
        keep = p["fnl_mask_override"] if "fnl_mask_override" in p else df["in_sec_cap"].to_numpy(dtype=bool) & df["in_rot_ok"].to_numpy(dtype=bool)

    elif cfg == "F1_STOCK_SOFT_M4":
        keep = p["fnl_mask_override"] if "fnl_mask_override" in p else df["in_sec_cap"].to_numpy(dtype=bool) & df["in_rot_ok"].to_numpy(dtype=bool)
        sc = sc - np.where((~ab20) & (~sB), 4, 0).astype(np.int32)

    elif cfg.startswith("F2_FLAT_SW2_TOP"):
        top_n = int(cfg.replace("F2_FLAT_SW2_TOP", "").split("_")[0])
        keep = (rk_nat_cap <= top_n) if p.get("keep_sw2_cap", False) else (rk_nat <= top_n)
        pen = int(p.get("below_ma20_pen", 0))
        if pen != 0:
            sc = sc - np.where((~ab20) & (~sB), pen, 0).astype(np.int32)

    elif cfg == "F3_NATIVE_SOFT":
        sec_pts = np.where(
            rk_nat <= int(p.get("rk_hi", 8)), int(p.get("b_hi", 10)),
            np.where(rk_nat <= int(p.get("rk_mid", 20)), int(p.get("b_mid", 4)),
                     np.where(rk_nat > int(p.get("rk_lo", 40)), int(p.get("b_lo", -8)), 0))
        ).astype(np.int32)
        sc = sc + sec_pts

    elif cfg == "F4_S3_TOP5_SOFT":
        rk_use = rk_t5n5 if bool(p.get("use_n5", False)) else rk_t5
        sec_pts = np.where(
            rk_use <= int(p.get("rk_hi", 8)), int(p.get("b_hi", 10)),
            np.where(rk_use <= int(p.get("rk_mid", 20)), int(p.get("b_mid", 4)),
                     np.where(rk_use > int(p.get("rk_lo", 40)), int(p.get("b_lo", -8)), 0))
        ).astype(np.int32)
        sc = sc + sec_pts

    elif cfg == "F5_REVERSE_ROT_SOFT":
        low_pb = (np.isfinite(k_dd40) & (k_dd40 <= -0.04)) | (np.isfinite(k_r20) & (k_r20 <= 0.06))
        fresh_up = (np.isfinite(k_r5) & (k_r5 >= 0.015)) | (np.isfinite(k_r3) & (k_r3 >= 0.008)) | (np.isfinite(k_d5) & (k_d5 >= 0.65))
        vol_surge = np.isfinite(k_shr) & (k_shr >= 1.05)
        not_hot = (stk < 2.0) & (~(np.isfinite(k_r20) & (k_r20 >= 0.15)))
        rot_sweet = low_pb & fresh_up & hl_pos & not_hot
        rot_strong = rot_sweet & vol_surge
        overhot = (stk >= 3.0) | (np.isfinite(k_r20) & (k_r20 >= 0.18))
        weak_cold = (np.isfinite(k_r5) & (k_r5 < -0.02)) & (~hl_pos)
        sec_pts = np.where(rot_strong, 12, np.where(rot_sweet, 8, np.where(overhot, -10, np.where(weak_cold, -6, 0)))).astype(np.int32)
        sc = sc + sec_pts

    elif cfg == "F6_NO_SEC_KEEP_R7":
        sc = sc - df["R6_sw2_cap_turn"].to_numpy(dtype=np.int32) - df["R11_sec_heat"].to_numpy(dtype=np.int32)

    elif cfg == "F6_PURE_STOCK":
        sc = (
            sc - df["R6_sw2_cap_turn"].to_numpy(dtype=np.int32)
            - df["R7_inst_theme"].to_numpy(dtype=np.int32)
            - df["R11_sec_heat"].to_numpy(dtype=np.int32)
            - df["R8_scen_tag"].to_numpy(dtype=np.int32)
        )
        rkw = df["rk_wave"].to_numpy(dtype=np.float32)
        rk20 = df["rk_20cm"].to_numpy(dtype=np.float32)
        mw = rkw >= 0.90
        stk_r7 = np.where(mw, 5, np.where(rk20 >= 0.90, 4, 0)).astype(np.int32)
        sc = sc + stk_r7 + np.where(ab20 & np.isfinite(p180) & (p180 >= 0.48) & (p180 <= 0.90), 6, 0).astype(np.int32)
        tie = (np.nan_to_num(df["brk180"].to_numpy(np.float32), nan=0.0) + 0.001 * np.clip(df["amt20_yi"].to_numpy(np.float32), 0.0, 100.0)).astype(np.float32)

    elif cfg == "F7_CUSTOM":
        fn = p["builder"]
        sc, tie, keep = fn(df, rebound_on, p)

    else:
        raise ValueError(f"Unknown cfg: {cfg}")

    if not keep.any():
        return df.iloc[0:0]

    out = pd.DataFrame({
        "j": df["j"].to_numpy(dtype=np.int32)[keep],
        "score": sc[keep].astype(np.int16),
        "tie": tie[keep].astype(np.float32),
        "sA_f": sA[keep],
        "sB_f": sB[keep],
    })
    ord_i = np.lexsort((-out["tie"].to_numpy(dtype=np.float32), -out["score"].to_numpy(dtype=np.int16)))
    return out.iloc[ord_i].reset_index(drop=True)


def simulate_s2_fast(
    env: dict,
    day_dfs: dict[int, pd.DataFrame],
    pit_names: dict,
    d_lo: str,
    d_hi: str | None,
    thr: int,
    cfg: str,
    params: dict | None = None,
    be_peak_ret: float | None = e21.BREAKEVEN_PEAK_RET,
    fnl_no_stock: np.ndarray | None = None,
    pre_sorted_days: dict[int, pd.DataFrame] | None = None,
) -> dict:
    """Bit-exact S2 V2.1 simulator over day_dfs or pre-sorted daily candidates."""
    p = params or {}
    dates, T = env["dates"], env["T"]
    i_lo = max(0, int(np.searchsorted(dates, d_lo, side="left")))
    i_hi = min(T - 1, (int(np.searchsorted(dates, d_hi, side="right")) - 1) if d_hi is not None else (T - 1))

    bear_gate = env[e21.BEAR_GATE_NAME]
    reb_ok = env["rebound_ok"]
    use_rot_gate = bool(p.get("use_rot_gate", True))
    ao, ac, ah, pac, ht = env["ao"], env["ac"], env["ah"], env["pac"], env["ht"]
    ma20, ma20_sl5 = env["ma20"], env["ma20_sl5"]
    buy_d, sell_d, gov = env["buy_d"], env["sell_d"], env["gov"]
    r1, r20, amt_y, a20 = env["r1"], env["r20"], env["amt_y"], env["a20"]

    cost_buy, cost_sell = s2e.cost_pair(30)
    cash, pos, last_exit = 1.0, None, -99
    pret = np.zeros(T, dtype=np.float64)
    trades: list[dict] = []

    def _rec_trade(pos_d: dict, ex_t: int, ex_px: float, proc: float, rsn: str) -> None:
        ts, j = pos_d["sig_t"], pos_d["j"]
        sig_ds = str(dates[ts])
        c6 = str(env["codes"][j])
        nm = cm.lookup_pit_name(c6, sig_ds, pit_names, str(env["tickers"][j]))
        mfe_d = cm.compute_forward_mfe_vx(
            pos_d["ent_t"], ts, np.array([j]), ht, ao, ah, ac, amt_y, a20, T, horizons=(20, 30, 40, 60)
        )
        trades.append({
            "sig_t": int(ts), "j": int(j), "ticker": str(env["tickers"][j]), "code": c6, "name": nm,
            "sw1": env["sw1_names"][int(env["sw1"][ts, j])],
            "sw2": env["sw2_names"][int(env["sw2"][ts, j])],
            "signal_date": sig_ds, "entry_date": str(dates[pos_d["ent_t"]]), "exit_date": str(dates[ex_t]),
            "year": int(sig_ds[:4]), "hold_days": int(ex_t - pos_d["ent_t"]),
            "pick_rank": int(pos_d["rank"]), "open_gap_pct": float(pos_d["gap"]),
            "score": int(pos_d["sc"]), "exit_reason": rsn,
            "entry_adj_px": float(pos_d["px_in"]), "exit_adj_px": float(ex_px),
            "ret": float(proc / pos_d["cb"] - 1.0), "ret_pct": round((proc / pos_d["cb"] - 1.0) * 100.0, 2),
            "mfe_h_20": round(float(mfe_d["mfe20"][0]), 2), "mfe_h_30": round(float(mfe_d["mfe30"][0]), 2),
            "mfe_h_40": round(float(mfe_d["mfe40"][0]), 2), "mfe_h_60": round(float(mfe_d["mfe60"][0]), 2),
            "vol_x_40": round(float(mfe_d["vx40"][0]), 2), "vol_x_60": round(float(mfe_d["vx60"][0]), 2),
        })

    for t in range(max(1, i_lo + 1), i_hi + 1):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if pos is not None and pos["pending"]:
            j = pos["j"]
            if ht[t, j] and sell_d[t, j] and np.isfinite(ao[t, j]) and ao[t, j] > 0:
                ex_px = float(ao[t, j])
                proc = pos["sh"] * ex_px * (1.0 - cost_sell)
                _rec_trade(pos, t, ex_px, proc, pos["reason"])
                cash = proc; pos = None; last_exit = t

        if pos is None and (t - last_exit >= 1):
            ts = t - 1
            allow_ts = bool(bear_gate[ts]) and ((not use_rot_gate) or bool(reb_ok[ts]))
            if allow_ts and ts in day_dfs:
                if pre_sorted_days is not None:
                    df_s = pre_sorted_days.get(ts)
                else:
                    p_day = dict(p)
                    if fnl_no_stock is not None:
                        df_d = day_dfs[ts]
                        p_day["fnl_mask_override"] = fnl_no_stock[ts, df_d["j"].to_numpy(dtype=np.int32)]
                    df_s = score_and_filter_day(day_dfs[ts], bool(reb_ok[ts]), cfg, p_day)

                if df_s is not None and not df_s.empty:
                    js_all = df_s["j"].to_numpy(dtype=np.int32)
                    buy_ok = np.asarray(buy_d[t, js_all], bool) & np.isfinite(ao[t, js_all]) & (np.asarray(ao[t, js_all]) > 0)
                    df_b = df_s[buy_ok]
                    for rk_i, row in enumerate(df_b.iloc[:e21.DEFER_TOP_N].itertuples(index=False), start=1):
                        if int(row.score) < thr:
                            break
                        jc = int(row.j)
                        if ht[t, jc] and pac[t, jc] > 0:
                            gap = float(ao[t, jc] / pac[t, jc] - 1.0)
                            r20v = float(r20[ts, jc]) if np.isfinite(r20[ts, jc]) else 0.0
                            if gap > 0.08 or (r20v > 0.0 and gap > 0.05):
                                continue
                            px = float(ao[t, jc]); cb = cash; sh = (cb / (1.0 + cost_buy)) / px; cash = 0.0
                            ent_b = bool(np.isfinite(ma20[ts, jc]) and ac[ts, jc] < ma20[ts, jc])
                            pos = {
                                "j": jc, "sig_t": ts, "ent_t": t, "px_in": px, "cb": cb, "sh": sh,
                                "last_ac": px, "peak_ret": 0.0, "pending": False, "reason": "",
                                "recl": not ent_b, "sc": int(row.score), "sA": bool(row.sA_f),
                                "sB": bool(row.sB_f), "gap": round(gap * 100.0, 2), "rank": rk_i,
                            }
                            break

        if pos is not None:
            j = pos["j"]
            cur_ac = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            cur_ret = cur_ac / pos["px_in"] - 1.0
            pos["peak_ret"] = max(pos["peak_ret"], cur_ret)
            end_eq = pos["sh"] * cur_ac
            if np.isfinite(ma20[t, j]) and cur_ac >= float(ma20[t, j]):
                pos["recl"] = True
            if not pos["pending"]:
                held = t - pos["ent_t"] + 1
                trig, rsn = False, ""
                if bool(gov[t, j]):
                    trig, rsn = True, "EXIT_GOV_VETO"
                elif be_peak_ret is not None and pos["peak_ret"] >= be_peak_ret and cur_ret <= e21.BREAKEVEN_BUF_RET:
                    trig, rsn = True, "EXIT_PROFIT_BREAKEVEN"
                elif pos["peak_ret"] >= e21.CLIMAX_PEAK_RET:
                    rl_v, xq_v = float(env["ret_lag"][t, j]), float(env["xq_5v60"][t, j])
                    r20_v, ar_v, up1_v, r1_v = float(r20[t, j]), float(env["amtr20"][t, j]), float(env["upsh1"][t, j]), float(r1[t, j])
                    if (np.isfinite(rl_v) and rl_v >= 0.85 and xq_v >= 2.5) or (np.isfinite(r20_v) and r20_v >= 0.35 and ar_v >= 2.2 and up1_v >= 0.35 and r1_v < 0):
                        trig, rsn = True, "EXIT_CLIMAX_CROWD"
                if not trig:
                    m20_v, m20s_v = float(ma20[t, j]), float(ma20_sl5[t, j])
                    if held >= e21.MIN_HOLD_DAYS and pos["recl"] and np.isfinite(m20_v) and cur_ac < m20_v and np.isfinite(m20s_v) and m20s_v < 0.0:
                        trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
                    elif (not pos["recl"]) and held >= 15 and np.isfinite(m20_v) and cur_ac < m20_v:
                        trig, rsn = True, "EXIT_SCENB_NO_RECLAIM"
                    elif held >= e21.MAX_HOLD_DAYS:
                        trig, rsn = True, f"EXIT_MAX_{e21.MAX_HOLD_DAYS}D"
                if trig:
                    pos["pending"] = True; pos["reason"] = rsn
        else:
            end_eq = cash
        pret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        j = pos["j"]; ex_px = pos["last_ac"]
        proc = pos["sh"] * ex_px * (1.0 - cost_sell)
        _rec_trade(pos, i_hi, ex_px, proc, "HOLDING_OPEN_EOD")

    return {"trades": pd.DataFrame(trades), "daily_ret": pret}
