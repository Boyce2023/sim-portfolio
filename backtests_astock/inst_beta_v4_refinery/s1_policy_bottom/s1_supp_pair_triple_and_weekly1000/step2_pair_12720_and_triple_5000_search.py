#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_pair_12720_and_triple_5000_search.py
InstBeta V4 S1 Supplement — Workstream 2 & Task 3:
  1. Audits ALL 160 cached Steel Factors (`W2A` 60 + `W2B` 60 + `W2C` 40) for fixed-sector bias,
     blacklisting `d6_us_semi_20d_x_a_semi_dd` / `d6_us_semi_60d_x_a_semi_ldr` and classifying the
     exact 142 STRICTLY Industry-Agnostic steel factors vs 18 fixed/partial-sector factors.
  2. Exhaustive Layer-1 Pair Search across ALL C(160, 2) = 12,720 pairs x 4 cooperation operators:
       - ADD:  0.5 * (rA + rB)
       - MUL:  rA * rB
       - GATE_AB: B sorted inside daily Top-30% of A
       - GATE_BA: A sorted inside daily Top-30% of B
     Operator selection & dark-horse discovery strictly locked on IS (2016-2023 / 2021-2023),
     then blind-tested on OOS (2024-2026 & 2025-2026).
     -> Outputs `pair_12720_synergy_leaderboard.csv` (12,720 rows).
  3. Exhaustive Layer-2 Nonlinear Triple Search across >= 5,400 unique triples:
     Takes Top 60 IS Dark-Horse pairs (30 strictly industry-agnostic + 30 best non-banned overall)
     x complementary 3rd factors across 3 nonlinear operators (MUL3, GEOM3, GATE_PAIR_C),
     strictly IS-locked -> blind OOS evaluated.
     -> Outputs `triple_5000_synergy_leaderboard.csv` (>= 5,000 rows).

ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
SEAL_DIR = S1_DIR / "s1_v4_final_seal"
OUT_DIR = S1_DIR / "s1_supp_pair_triple_and_weekly1000"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SEAL_DIR))
sys.path.insert(0, str(S1_DIR / "a2_crossdomain_master"))
sys.path.insert(0, str(S1_DIR / "a2_wave2_burst"))
sys.path.insert(0, str(S1_DIR / "w567a_entry_exit_hold_grid"))

from s1_grand_seal_engine import GrandSealEnv, build_gs_entry_schedule

BANNED_SEMI_FACTORS = {
    "d6_us_semi_20d_x_a_semi_dd",
    "d6_us_semi_60d_x_a_semi_ldr",
}

FIXED_SECTOR_FACTORS = {
    "d1_route3_tech_policy_named",
    "d1_ns_semi_x_hardtech_dd",
    "d1_p2_surp_x_hardtech",
    "d1_hl_mareform_x_mid_tech",
    "d1_hl_techref_x_rd_cl",
    "d6_us_semi_20d_x_a_semi_dd",
    "d6_us_cloud_20d_x_a_sw_dd",
    "d1_fn_tech_z_x_hardtech",
    "d6_us_mat_60d_x_a_mat_dd",
    "d1_hl_techref_x_semi_20cm",
    "d4c_mainop_top_gm_x_ht_rev",
    "d1_ns_semi_x_20cm_rd",
    "d1_route_phase2_day4_15_tech",
    "d6_hk_tech_5d_x_tmt_prevldr",
    "d1_ns_re_x_dd60",
    "d6_us_semi_60d_x_a_semi_ldr",
    "d1_p3_mkt_green_minus_red_x_growth",
    "d1_route_3way_x_dd120",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def load_factor_catalog() -> list[dict]:
    """Load ordered 160 factors (`W2A 60 + W2B 60 + W2C 40`) with verified era & agnostic metadata."""
    meta_specs = [
        ("W2A", S1_DIR / "_cache/w2a_top60_factors/_meta.json", S1_DIR / "w2a_500_pv_chip_pm_factors/w2a_top60_steel_factors.json", "top60_steel_factors"),
        ("W2B", S1_DIR / "_cache/w2b_top60_factors/_meta.json", S1_DIR / "w2b_550_policy_heat_buyside_factors/w2b_top60_steel_factors.json", "top60_steel_factors"),
        ("W2C", S1_DIR / "_cache/w2c_top40_factors/_meta.json", S1_DIR / "w2c_200_broker_concept_factors/w2c_top40_steel_factors.json", "top40_steel_factors"),
    ]
    cat = []
    seen = set()
    for src, mp, jp, jkey in meta_specs:
        m = json.loads(mp.read_text(encoding="utf-8"))
        jlist = json.loads(jp.read_text(encoding="utf-8"))[jkey]
        jmap = {r["factor"]: r for r in jlist}
        for fn in m["factors"]:
            assert fn not in seen, f"Duplicate factor name: {fn}"
            seen.add(fn)
            jr = jmap.get(fn, {})
            era = jr.get("era_scope") or ("10y_full" if src == "W2A" else "2021_plus_only")
            cat.append({
                "idx": len(cat),
                "factor": fn,
                "source": src,
                "era_scope": era,
                "domain": jr.get("domain", ""),
                "banned_semi": fn in BANNED_SEMI_FACTORS,
                "fixed_sector": fn in FIXED_SECTOR_FACTORS,
                "strict_industry_agnostic": fn not in FIXED_SECTOR_FACTORS,
            })
    assert len(cat) == 160, f"Expected 160 factors, got {len(cat)}"
    return cat


def build_event_tensor(env: GrandSealEnv, cat: list[dict]) -> dict:
    """
    Build padded `(D, K)` candidate pool tensor over S1 active signal days
    (`ClusterRelay_Win5 | TwoStage_Relay` on `Ladder_S1_F616`, >=5 clean buyable candidates/day,
    strictly `amt20 >= 2.0yi`, buyable open, `gap in [-2.5%, +5.5%]`), with exact net-30bps
    forward open-to-open returns (`r10`, `r20`, `rblend`).
    """
    t0 = time.time()
    cr, _, _ = build_gs_entry_schedule(env, "Ladder_S1_F616", "ClusterRelay_Win5", "Slots_1")
    s2, _, _ = build_gs_entry_schedule(env, "Ladder_S1_F616", "TwoStage_Relay", "DynSlot_1_2")
    active = cr | s2

    T = env.T
    adj_o = env.adj_open
    buy_op = env.buy_open
    sell_op = env.sell_open
    last_idx = env.last_idx
    bc, sc = 0.00125, 0.00175

    day_records = []
    for t in np.flatnonzero(active):
        if t >= T - 12:
            continue
        m_eod = env._get_eod_liq2yi(t)
        roe = np.nan_to_num(env.roe_pit[t], nan=-999.0)
        ocf = np.nan_to_num(env.ocf_ps_pit[t], nan=-999.0)
        rvy = np.nan_to_num(env.rev_yoy[t], nan=-999.0)
        not_collapse = ((roe > -15.0) | (ocf > 0.0)) & ((rvy > -35.0) | (rvy < -900.0))

        sw2_id = np.clip(env.sw_l2[t], 0, len(env.sw2_names) - 1)
        has_sw = (env.sw_l2[t] >= 0) & (env.sw_l2[t] < len(env.sw2_names))
        has_heat = (env.sw2_flash_avail_t1[t] == 1)
        ret_pct = np.where(has_sw, np.nan_to_num(env.sw2_ret_pct_t1[t, sw2_id], nan=0.5), 0.5)
        sw2_r60 = np.where(has_sw, np.nan_to_num(env.sw2_ret60[t, sw2_id], nan=0.0), 0.0)
        ind_p95 = np.where(has_sw, env.ind_rep_p95[t, sw2_id], 0)
        ind_overheat = (ind_p95 == 1) & (sw2_r60 >= 0.25) & ((ret_pct >= 0.70) if has_heat else True)
        tox = (env.reg_tox_90d[t] == 1) | (env.zt_150yi_trap_5d[t] == 1) | ind_overheat

        is_20_s = env.is_kcb | (env.is_cyb if t >= env.i20_idx else False)
        is_20_b = is_20_s if t >= env.i20_idx else (env.is_kcb | env.is_cyb | (np.nan_to_num(env.mr40[t], nan=0.0) >= 0.25))
        dd60 = np.nan_to_num(env.dd60[t], nan=0.0)
        dd120 = np.nan_to_num(env.dd120[t], nan=0.0)
        r1 = np.nan_to_num(env.ret_1d[t], nan=0.0)
        asp = np.nan_to_num(env.amt_spk[t], nan=1.0)

        cm = (
            m_eod & (~tox) & (env.preann_neg[t] == 0) & (env.br_down_60d[t] < 1.0)
            & not_collapse & is_20_b & ((dd60 <= -0.14) | (dd120 <= -0.20)) & (r1 >= 0.03) & (asp >= 1.05)
            & buy_op[t]
        )
        js_cand = np.flatnonzero(cm)
        valid_j, r10_l, r20_l, rb_l = [], [], [], []
        for j in js_cand:
            j = int(j)
            op1 = float(adj_o[t + 1, j])
            pc = float(env.adj_c_ff[t, j])
            if not (np.isfinite(op1) and op1 > 0 and np.isfinite(pc) and pc > 0):
                continue
            gap = op1 / pc - 1.0
            if gap < -0.025 or gap > 0.055:
                continue
            epx = op1 * (1.0 + bc)

            tx10 = min(t + 11, T - 1)
            while tx10 < min(t + 16, T - 1) and not bool(sell_op[tx10, j]) and tx10 < int(last_idx[j]):
                tx10 += 1
            x10 = float(adj_o[tx10, j]) if (bool(sell_op[tx10, j]) and np.isfinite(adj_o[tx10, j]) and adj_o[tx10, j] > 0) else float(env.adj_c_ff[min(tx10, max(0, int(last_idx[j]))), j])
            ret10 = x10 * (1.0 - sc) / epx - 1.0

            if t + 21 < T:
                tx20 = min(t + 21, T - 1)
                while tx20 < min(t + 26, T - 1) and not bool(sell_op[tx20, j]) and tx20 < int(last_idx[j]):
                    tx20 += 1
                x20 = float(adj_o[tx20, j]) if (bool(sell_op[tx20, j]) and np.isfinite(adj_o[tx20, j]) and adj_o[tx20, j] > 0) else float(env.adj_c_ff[min(tx20, max(0, int(last_idx[j]))), j])
                ret20 = x20 * (1.0 - sc) / epx - 1.0
                ret_b = 0.5 * ret10 + 0.5 * ret20
            else:
                ret20 = ret10
                ret_b = ret10

            valid_j.append(j)
            r10_l.append(ret10)
            r20_l.append(ret20)
            rb_l.append(ret_b)

        if len(valid_j) >= 5:
            day_records.append({
                "t": int(t),
                "date": str(env.dates[t]),
                "js": np.array(valid_j, dtype=np.int32),
                "r10": np.array(r10_l, dtype=np.float32),
                "r20": np.array(r20_l, dtype=np.float32),
                "rblend": np.array(rb_l, dtype=np.float32),
            })

    D = len(day_records)
    K_max = max(len(d["js"]) for d in day_records)
    F = len(cat)

    dates_ev = np.array([d["date"] for d in day_records], dtype="<U10")
    valid_dk = np.zeros((D, K_max), dtype=bool)
    ret10_dk = np.zeros((D, K_max), dtype=np.float32)
    ret20_dk = np.zeros((D, K_max), dtype=np.float32)
    retb_dk = np.zeros((D, K_max), dtype=np.float32)
    # Within-day standardized rank of retblend for fast O(1) vector Spearman IC
    ret_ic_z = np.zeros((D, K_max), dtype=np.float32)

    for di, drec in enumerate(day_records):
        k = len(drec["js"])
        valid_dk[di, :k] = True
        ret10_dk[di, :k] = drec["r10"]
        ret20_dk[di, :k] = drec["r20"]
        retb_dk[di, :k] = drec["rblend"]
        rk = rankdata(drec["rblend"], method="average")
        rk = rk - np.mean(rk)
        nrm = np.sqrt(np.sum(rk * rk))
        if nrm > 1e-12:
            ret_ic_z[di, :k] = (rk / nrm).astype(np.float32)

    R_fdk = np.full((F, D, K_max), np.nan, dtype=np.float32)
    RP_fdk = np.full((F, D, K_max), np.nan, dtype=np.float32)
    active_fd = np.zeros((F, D), dtype=bool)

    for fi, fc in enumerate(cat):
        fn = fc["factor"]
        for di, drec in enumerate(day_records):
            t = drec["t"]
            rk = env._causal_rank01(t, fn)
            if rk is None:
                continue
            vals = rk[drec["js"]].astype(np.float32)
            fin = np.isfinite(vals)
            if int(np.sum(fin)) < max(4, int(0.4 * len(vals))):
                continue
            # Impute occasional missing stock inside valid active day to 0.50 (strictly neutral)
            v_use = np.where(fin, vals, np.float32(0.50))
            k = len(vals)
            R_fdk[fi, di, :k] = v_use
            # Within-day pool rank in [0, 1] for exact Top-30% conditional gating
            RP_fdk[fi, di, :k] = ((rankdata(v_use, method="average") - 0.5) / float(k)).astype(np.float32)
            active_fd[fi, di] = True
        env._rk_all_cache.clear()

    print(f"[Tensor Built] D={D} active days, K_max={K_max}, total_samples={int(np.sum(valid_dk))} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)
    return {
        "dates": dates_ev,
        "D": D,
        "K_max": K_max,
        "valid_dk": valid_dk,
        "ret10_dk": ret10_dk,
        "ret20_dk": ret20_dk,
        "retb_dk": retb_dk,
        "ret_ic_z": ret_ic_z,
        "R_fdk": R_fdk,
        "RP_fdk": RP_fdk,
        "active_fd": active_fd,
    }


def eval_scores_batch(
    scores_bdk: np.ndarray,
    active_bd: np.ndarray,
    ten: dict,
    era_masks: dict[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    """
    Pure vectorized evaluation for a batch of B candidate strategies `(B, D, K)` with `active_bd (B, D)`:
      - Exact within-day Top-3 & Top-1 equal-weight net 30bps return & WR
      - Exact within-day Pearson correlation with `ret_ic_z` (exact rank-based IC on pool!)
    Wait: rank-ordering `scores_bdk` along `axis=2` via `argsort(argsort)` gives exact Spearman IC too!
    """
    B, D, K = scores_bdk.shape
    v_dk = ten["valid_dk"]
    r10_dk = ten["ret10_dk"]
    r20_dk = ten["ret20_dk"]
    rb_dk = ten["retb_dk"]
    rz_dk = ten["ret_ic_z"]

    # Mask invalid stock positions with -1e9 so argpartition/argmax NEVER pick padded columns
    sc_masked = np.where(v_dk[None, :, :], np.nan_to_num(scores_bdk, nan=-1e8), np.float32(-1e9))

    # Top-1 pick per (b, d)
    top1_k = np.argmax(sc_masked, axis=2)  # (B, D)
    d_grid = np.arange(D, dtype=np.int32)[None, :]
    t1_rb = rb_dk[d_grid, top1_k]  # (B, D)
    t1_r10 = r10_dk[d_grid, top1_k]
    t1_r20 = r20_dk[d_grid, top1_k]

    # Top-3 picks per (b, d) (K >= 5 guaranteed on all D days!)
    top3_k = np.argpartition(-sc_masked, kth=2, axis=2)[:, :, :3]  # (B, D, 3)
    d3_grid = np.arange(D, dtype=np.int32)[None, :, None]
    t3_rb = np.mean(rb_dk[d3_grid, top3_k], axis=2)  # (B, D)
    t3_r10 = np.mean(r10_dk[d3_grid, top3_k], axis=2)
    t3_r20 = np.mean(r20_dk[d3_grid, top3_k], axis=2)

    # Exact within-day rank correlation (`IC`): rank sc_masked among valid columns
    # Trick: argsort(argsort(sc_masked)) on valid positions -> subtract valid padding offset!
    # Because padded positions have -1e9 < real values >= -1e8, padded positions rank 0..n_pad-1!
    n_valid_d = np.sum(v_dk, axis=1, dtype=np.float32)  # (D,)
    n_pad_d = (K - n_valid_d)[None, :, None]
    rk_raw = np.argsort(np.argsort(sc_masked, axis=2, kind="quicksort"), axis=2, kind="quicksort").astype(np.float32)
    rk_v = np.where(v_dk[None, :, :], rk_raw - n_pad_d + np.float32(1.0), np.float32(0.0))
    mu_d = np.where(v_dk[None, :, :], (n_valid_d[None, :, None] + np.float32(1.0)) * np.float32(0.5), np.float32(0.0))
    rk_c = rk_v - mu_d
    ss_b = np.sum(rk_c * rk_c, axis=2)
    ic_bd = np.einsum("bdk,dk->bd", rk_c, rz_dk) / np.sqrt(np.maximum(ss_b, np.float32(1e-12)))

    out: dict[str, dict[str, np.ndarray]] = {}
    for ek, em in era_masks.items():
        m_bd = active_bd & em[None, :]  # (B, D)
        cnt = np.sum(m_bd, axis=1).astype(np.float32)  # (B,)
        safe_cnt = np.maximum(cnt, np.float32(1.0))

        def _agg(arr: np.ndarray) -> np.ndarray:
            return np.where(cnt > 0, np.sum(np.where(m_bd, arr, 0.0), axis=1) / safe_cnt, np.nan)

        def _wr(arr: np.ndarray) -> np.ndarray:
            return np.where(cnt > 0, np.sum(np.where(m_bd & (arr > 0.0), 1.0, 0.0), axis=1) / safe_cnt * 100.0, np.nan)

        out[ek] = {
            "n": cnt,
            "ic": _agg(ic_bd),
            "t3_ret": _agg(t3_rb) * 100.0,
            "t3_r10": _agg(t3_r10) * 100.0,
            "t3_r20": _agg(t3_r20) * 100.0,
            "t3_wr": _wr(t3_rb),
            "t1_ret": _agg(t1_rb) * 100.0,
            "t1_r20": _agg(t1_r20) * 100.0,
            "t1_wr": _wr(t1_rb),
        }
    return out


def main() -> None:
    t0 = time.time()
    env = GrandSealEnv()
    cat = load_factor_catalog()
    ten = build_event_tensor(env, cat)

    dates_ev = ten["dates"]
    era_masks = {
        "IS_16_23": dates_ev <= "2023-12-31",
        "IS_21_23": (dates_ev >= "2021-01-01") & (dates_ev <= "2023-12-31"),
        "IS_16_24": dates_ev <= "2024-12-31",
        "OOS_24_26": dates_ev >= "2024-01-01",
        "OOS_25_26": dates_ev >= "2025-01-01",
        "FULL_10Y": np.ones(ten["D"], dtype=bool),
    }

    R = ten["R_fdk"]     # (160, D, K) float32
    RP = ten["RP_fdk"]   # (160, D, K) float32
    ACT = ten["active_fd"]

    # Precompute all 160 single-factor own-active baselines for quick reference
    sing_full = eval_scores_batch(R, ACT, ten, era_masks)

    # =========================================================================
    # LAYER 1: EXHAUSTIVE C(160, 2) = 12,720 PAIRS x 4 OPERATORS
    # =========================================================================
    print("[Layer 1] Running exhaustive C(160, 2) = 12,720 pairs x 4 operators...", flush=True)
    pairs_i, pairs_j = np.triu_indices(160, k=1)
    n_pairs = len(pairs_i)
    assert n_pairs == 12720, f"Expected 12720 pairs, got {n_pairs}"

    BATCH = 320
    op_names = ("ADD", "MUL", "GATE_AB", "GATE_BA")
    pair_rows = []

    for b0 in range(0, n_pairs, BATCH):
        b1 = min(n_pairs, b0 + BATCH)
        bi = pairs_i[b0:b1]
        bj = pairs_j[b0:b1]
        B_cur = len(bi)

        r_a = R[bi]     # (B, D, K)
        r_b = R[bj]
        rp_a = RP[bi]
        rp_b = RP[bj]
        act_ab = ACT[bi] & ACT[bj]

        # Also evaluate single A and single B on exact SAME common active mask `act_ab`!
        sa_comm = eval_scores_batch(r_a, act_ab, ten, era_masks)
        sb_comm = eval_scores_batch(r_b, act_ab, ten, era_masks)

        # Evaluate all 4 cooperation operators
        res_ops = {}
        res_ops["ADD"] = eval_scores_batch(np.float32(0.5) * (r_a + r_b), act_ab, ten, era_masks)
        res_ops["MUL"] = eval_scores_batch(r_a * r_b, act_ab, ten, era_masks)
        res_ops["GATE_AB"] = eval_scores_batch(r_b + np.where(rp_a >= np.float32(0.70), np.float32(2.0), np.float32(0.0)), act_ab, ten, era_masks)
        res_ops["GATE_BA"] = eval_scores_batch(r_a + np.where(rp_b >= np.float32(0.70), np.float32(2.0), np.float32(0.0)), act_ab, ten, era_masks)

        for k in range(B_cur):
            ia, ib = int(bi[k]), int(bj[k])
            ca, cb = cat[ia], cat[ib]

            # STRICT IS-LOCKED operator choice (`IS_16_23`): choose operator maximizing IS composite (IC + 0.35*T3_WR/100 + 0.5*T3_Ret/100)
            best_op = "ADD"
            best_is_obj = -1e9
            for opn in op_names:
                r_is = res_ops[opn]["IS_16_23"]
                ic_v = float(r_is["ic"][k]) if np.isfinite(r_is["ic"][k]) else -1.0
                wr_v = float(r_is["t3_wr"][k]) if np.isfinite(r_is["t3_wr"][k]) else 0.0
                rt_v = float(r_is["t3_ret"][k]) if np.isfinite(r_is["t3_ret"][k]) else -50.0
                obj = ic_v + 0.004 * wr_v + 0.005 * rt_v
                if obj > best_is_obj:
                    best_is_obj = obj
                    best_op = opn

            ro = res_ops[best_op]
            # Compare against max(A, B) on exact same common days!
            ic_a_is = float(sa_comm["IS_16_23"]["ic"][k]); ic_b_is = float(sb_comm["IS_16_23"]["ic"][k])
            ic_a_oos = float(sa_comm["OOS_24_26"]["ic"][k]); ic_b_oos = float(sb_comm["OOS_24_26"]["ic"][k])
            wr_a_is = float(sa_comm["IS_16_23"]["t3_wr"][k]); wr_b_is = float(sb_comm["IS_16_23"]["t3_wr"][k])
            wr_a_oos = float(sa_comm["OOS_24_26"]["t3_wr"][k]); wr_b_oos = float(sb_comm["OOS_24_26"]["t3_wr"][k])
            t1wr_a_is = float(sa_comm["IS_16_23"]["t1_wr"][k]); t1wr_b_is = float(sb_comm["IS_16_23"]["t1_wr"][k])

            p_ic_is = float(ro["IS_16_23"]["ic"][k])
            p_ic_oos = float(ro["OOS_24_26"]["ic"][k])
            p_wr_is = float(ro["IS_16_23"]["t3_wr"][k])
            p_wr_oos = float(ro["OOS_24_26"]["t3_wr"][k])
            p_t1wr_is = float(ro["IS_16_23"]["t1_wr"][k])

            max_ic_is = np.nanmax([ic_a_is, ic_b_is])
            max_ic_oos = np.nanmax([ic_a_oos, ic_b_oos])
            max_wr_is = np.nanmax([wr_a_is, wr_b_is])
            max_wr_oos = np.nanmax([wr_a_oos, wr_b_oos])
            max_t1wr_is = np.nanmax([t1wr_a_is, t1wr_b_is])

            syn_ic_is = p_ic_is - max_ic_is
            syn_ic_oos = p_ic_oos - max_ic_oos
            syn_wr_is = p_wr_is - max_wr_is
            syn_wr_oos = p_wr_oos - max_wr_oos
            syn_t1wr_is = p_t1wr_is - max_t1wr_is

            # Also track best ADD vs MUL vs GATE on IS to measure nonlinear gain over simple ADD
            add_ic_is = float(res_ops["ADD"]["IS_16_23"]["ic"][k])
            nonlin_gain_ic_is = p_ic_is - add_ic_is

            dark_horse_is = bool(np.isfinite(syn_ic_is) and np.isfinite(syn_wr_is) and (syn_ic_is > 0.02) and (syn_wr_is > 0.0))
            dark_horse_is_and_oos = bool(dark_horse_is and np.isfinite(syn_ic_oos) and (syn_ic_oos > 0.0) and (syn_wr_oos >= 0.0))

            pair_rows.append({
                "idx_a": ia,
                "idx_b": ib,
                "factor_a": ca["factor"],
                "factor_b": cb["factor"],
                "src_a": ca["source"],
                "src_b": cb["source"],
                "cross_source": ca["source"] != cb["source"],
                "era_a": ca["era_scope"],
                "era_b": cb["era_scope"],
                "strict_industry_agnostic": bool(ca["strict_industry_agnostic"] and cb["strict_industry_agnostic"]),
                "banned_semi": bool(ca["banned_semi"] or cb["banned_semi"]),
                "best_op_is": best_op,
                "n_is1623": int(ro["IS_16_23"]["n"][k]),
                "n_oos2426": int(ro["OOS_24_26"]["n"][k]),
                "ic_a_is": round(ic_a_is, 4) if np.isfinite(ic_a_is) else np.nan,
                "ic_b_is": round(ic_b_is, 4) if np.isfinite(ic_b_is) else np.nan,
                "wr_a_is": round(wr_a_is, 1) if np.isfinite(wr_a_is) else np.nan,
                "wr_b_is": round(wr_b_is, 1) if np.isfinite(wr_b_is) else np.nan,
                "pair_ic_is1623": round(p_ic_is, 4),
                "pair_t3wr_is1623": round(p_wr_is, 1),
                "pair_t3ret_is1623": round(float(ro["IS_16_23"]["t3_ret"][k]), 2),
                "pair_t1wr_is1623": round(p_t1wr_is, 1),
                "pair_t1ret_is1623": round(float(ro["IS_16_23"]["t1_ret"][k]), 2),
                "pair_ic_is1624": round(float(ro["IS_16_24"]["ic"][k]), 4),
                "pair_t3wr_is1624": round(float(ro["IS_16_24"]["t3_wr"][k]), 1),
                "pair_t1ret_is1624": round(float(ro["IS_16_24"]["t1_ret"][k]), 2),
                "pair_ic_oos2426": round(p_ic_oos, 4),
                "pair_t3wr_oos2426": round(p_wr_oos, 1),
                "pair_t3ret_oos2426": round(float(ro["OOS_24_26"]["t3_ret"][k]), 2),
                "pair_t1wr_oos2426": round(float(ro["OOS_24_26"]["t1_wr"][k]), 1),
                "pair_t1ret_oos2426": round(float(ro["OOS_24_26"]["t1_ret"][k]), 2),
                "pair_ic_oos2526": round(float(ro["OOS_25_26"]["ic"][k]), 4),
                "pair_t3wr_oos2526": round(float(ro["OOS_25_26"]["t3_wr"][k]), 1),
                "pair_t1ret_oos2526": round(float(ro["OOS_25_26"]["t1_ret"][k]), 2),
                "pair_ic_full": round(float(ro["FULL_10Y"]["ic"][k]), 4),
                "pair_t3wr_full": round(float(ro["FULL_10Y"]["t3_wr"][k]), 1),
                "pair_t3ret_full": round(float(ro["FULL_10Y"]["t3_ret"][k]), 2),
                "pair_t1wr_full": round(float(ro["FULL_10Y"]["t1_wr"][k]), 1),
                "pair_t1ret_full": round(float(ro["FULL_10Y"]["t1_ret"][k]), 2),
                "synergy_ic_is": round(syn_ic_is, 4),
                "synergy_t3wr_is": round(syn_wr_is, 2),
                "synergy_t1wr_is": round(syn_t1wr_is, 2),
                "synergy_ic_oos": round(syn_ic_oos, 4),
                "synergy_t3wr_oos": round(syn_wr_oos, 2),
                "nonlin_vs_add_ic_is": round(nonlin_gain_ic_is, 4),
                "is_dark_horse": dark_horse_is,
                "is_and_oos_dark_horse": dark_horse_is_and_oos,
            })

    df_pairs = pd.DataFrame(pair_rows)
    # Sort strictly by IS Dark-Horse strength + Synergy + T3WR/IC so IS->OOS integrity is crystal clear
    df_pairs["is_score"] = (
        df_pairs["is_dark_horse"].astype(float) * 2.0
        + df_pairs["pair_ic_is1623"].fillna(0.0) * 3.0
        + df_pairs["synergy_ic_is"].clip(-0.1, 0.2).fillna(0.0) * 4.0
        + df_pairs["pair_t3wr_is1623"].fillna(50.0) * 0.015
        + df_pairs["pair_t1ret_is1623"].clip(-5.0, 20.0).fillna(0.0) * 0.02
    )
    df_pairs = df_pairs.sort_values("is_score", ascending=False).reset_index(drop=True)
    df_pairs.to_csv(OUT_DIR / "pair_12720_synergy_leaderboard.csv", index=False, encoding="utf-8-sig")
    print(
        f"[Layer 1 Done] {len(df_pairs)} pairs | IS Dark Horses={int(df_pairs['is_dark_horse'].sum())} "
        f"| IS+OOS Dark Horses={int(df_pairs['is_and_oos_dark_horse'].sum())} "
        f"| Agnostic IS+OOS={int((df_pairs['is_and_oos_dark_horse'] & df_pairs['strict_industry_agnostic']).sum())} "
        f"| {time.time()-t0:.1f}s | RSS={rss_mb()} MB",
        flush=True,
    )

    # =========================================================================
    # LAYER 2: >= 5,400 NONLINEAR TRIPLES FROM TOP 60 IS DARK HORSES x ORTHO 3RD FACTORS
    # =========================================================================
    print("[Layer 2] Selecting Top 60 IS Dark-Horse pairs & expanding >= 5,400 triples...", flush=True)
    # Strictly filter using ONLY IS metrics (zero OOS peeking!) and zero banned semi!
    non_ban = df_pairs[(~df_pairs["banned_semi"]) & (df_pairs["n_is1623"] >= 30)].copy()

    # 30 strictly industry-agnostic IS dark horses (prioritizing cross_source & synergy)
    ag_dh = non_ban[non_ban["strict_industry_agnostic"]].copy()
    ag_dh["dh_rank_sc"] = (
        ag_dh["is_dark_horse"].astype(float) * 3.0
        + ag_dh["cross_source"].astype(float) * 0.3
        + ag_dh["synergy_ic_is"].clip(-0.1, 0.2) * 5.0
        + ag_dh["synergy_t3wr_is"].clip(-10, 20) * 0.05
        + ag_dh["pair_ic_is1623"] * 3.0
        + ag_dh["pair_t3wr_is1623"] * 0.015
    )
    top30_ag = ag_dh.sort_values("dh_rank_sc", ascending=False).head(30)

    # 30 additional best non-banned IS dark horses (excluding already picked pairs)
    used_pairs = set(zip(top30_ag["idx_a"].tolist(), top30_ag["idx_b"].tolist()))
    rem = non_ban[~non_ban.apply(lambda r: (int(r["idx_a"]), int(r["idx_b"])) in used_pairs, axis=1)].copy()
    rem["dh_rank_sc"] = (
        rem["is_dark_horse"].astype(float) * 3.0
        + rem["cross_source"].astype(float) * 0.3
        + rem["synergy_ic_is"].clip(-0.1, 0.2) * 5.0
        + rem["synergy_t3wr_is"].clip(-10, 20) * 0.05
        + rem["pair_ic_is1623"] * 3.0
        + rem["pair_t3wr_is1623"] * 0.015
    )
    top30_all = rem.sort_values("dh_rank_sc", ascending=False).head(30)
    top60_pairs = pd.concat([top30_ag, top30_all], ignore_index=True)

    # Rank candidate 3rd factors strictly by IS (`IS_16_23` / `IS_21_23`) single-factor IC + T3WR, zero banned semi
    single_rank = []
    for fc in cat:
        if fc["banned_semi"]:
            continue
        fi = fc["idx"]
        ic_v = float(sing_full["IS_16_23"]["ic"][fi])
        wr_v = float(sing_full["IS_16_23"]["t3_wr"][fi])
        n_v = float(sing_full["IS_16_23"]["n"][fi])
        sc_f = (ic_v if np.isfinite(ic_v) else 0.0) * 2.0 + (wr_v / 100.0 if np.isfinite(wr_v) else 0.0) + (0.2 if fc["strict_industry_agnostic"] else 0.0)
        single_rank.append((fi, sc_f, n_v))
    single_rank.sort(key=lambda x: -x[1])
    # Pick top 102 complementary 3rd factors (ensuring W2A, W2B, W2C all richly represented)
    c_pool = [x[0] for x in single_rank[:108]]

    triple_tuples = []
    seen_triples = set()
    pair_ref_map = {}
    for _, pr in top60_pairs.iterrows():
        ia, ib = int(pr["idx_a"]), int(pr["idx_b"])
        for ic in c_pool:
            if ic == ia or ic == ib:
                continue
            key = tuple(sorted((ia, ib, ic)))
            if key in seen_triples:
                continue
            seen_triples.add(key)
            triple_tuples.append((ia, ib, ic, str(pr["best_op_is"])))
            pair_ref_map[(ia, ib, ic)] = pr
            if len(triple_tuples) >= 6000:
                break
        if len(triple_tuples) >= 6000:
            break

    n_tri = len(triple_tuples)
    assert n_tri >= 5000, f"Expected >= 5000 triples, got {n_tri}"
    print(f"[Layer 2] Evaluating {n_tri} unique nonlinear triples x 3 operators...", flush=True)

    BATCH_T = 240
    tri_rows = []
    t_ops = ("MUL3", "GEOM3", "GATE_PAIR_C")

    for b0 in range(0, n_tri, BATCH_T):
        b1 = min(n_tri, b0 + BATCH_T)
        chunk = triple_tuples[b0:b1]
        ti_a = np.array([x[0] for x in chunk], dtype=np.int32)
        ti_b = np.array([x[1] for x in chunk], dtype=np.int32)
        ti_c = np.array([x[2] for x in chunk], dtype=np.int32)
        B_cur = len(chunk)

        ra = R[ti_a]; rb = R[ti_b]; rc = R[ti_c]
        rpa = RP[ti_a]; rpb = RP[ti_b]
        act_abc = ACT[ti_a] & ACT[ti_b] & ACT[ti_c]

        # Base pair score using its IS-best op on `act_abc`
        pair_sc = np.empty((B_cur, ten["D"], ten["K_max"]), dtype=np.float32)
        for k, (_, _, _, bop) in enumerate(chunk):
            if bop == "ADD":
                pair_sc[k] = np.float32(0.5) * (ra[k] + rb[k])
            elif bop == "MUL":
                pair_sc[k] = ra[k] * rb[k]
            elif bop == "GATE_AB":
                pair_sc[k] = rb[k] + np.where(rpa[k] >= np.float32(0.70), np.float32(2.0), np.float32(0.0))
            else:
                pair_sc[k] = ra[k] + np.where(rpb[k] >= np.float32(0.70), np.float32(2.0), np.float32(0.0))

        # Re-evaluate pair_sc and single C on EXACT `act_abc` common dates for fair triple synergy
        p_comm = eval_scores_batch(pair_sc, act_abc, ten, era_masks)
        c_comm = eval_scores_batch(rc, act_abc, ten, era_masks)

        # Within-day top 30% gate from pair_sc
        v_dk = ten["valid_dk"]
        n_val = np.sum(v_dk, axis=1, dtype=np.float32)
        n_pad = (ten["K_max"] - n_val)[None, :, None]
        p_mask = np.where(v_dk[None, :, :], np.nan_to_num(pair_sc, nan=-1e8), np.float32(-1e9))
        p_rk_raw = np.argsort(np.argsort(p_mask, axis=2, kind="quicksort"), axis=2, kind="quicksort").astype(np.float32)
        p_pct = (p_rk_raw - n_pad + np.float32(0.5)) / np.maximum(n_val[None, :, None], np.float32(1.0))

        res_t = {}
        res_t["MUL3"] = eval_scores_batch(ra * rb * rc, act_abc, ten, era_masks)
        res_t["GEOM3"] = eval_scores_batch(
            np.cbrt((np.float32(0.15) + np.clip(ra, 0.0, 1.0)) * (np.float32(0.15) + np.clip(rb, 0.0, 1.0)) * (np.float32(0.15) + np.clip(rc, 0.0, 1.0))) - np.float32(0.15),
            act_abc, ten, era_masks,
        )
        res_t["GATE_PAIR_C"] = eval_scores_batch(
            rc + np.where(v_dk[None, :, :] & (p_pct >= np.float32(0.70)), np.float32(2.0), np.float32(0.0)),
            act_abc, ten, era_masks,
        )

        for k in range(B_cur):
            ia, ib, ic, bop = chunk[k]
            ca, cb, cc = cat[ia], cat[ib], cat[ic]

            best_top = "GEOM3"
            best_is_obj = -1e9
            for opn in t_ops:
                r_is = res_t[opn]["IS_16_23"]
                ic_v = float(r_is["ic"][k]) if np.isfinite(r_is["ic"][k]) else -1.0
                wr_v = float(r_is["t3_wr"][k]) if np.isfinite(r_is["t3_wr"][k]) else 0.0
                rt_v = float(r_is["t3_ret"][k]) if np.isfinite(r_is["t3_ret"][k]) else -50.0
                obj = ic_v + 0.004 * wr_v + 0.005 * rt_v
                if obj > best_is_obj:
                    best_is_obj = obj
                    best_top = opn

            rt = res_t[best_top]
            t_ic_is = float(rt["IS_16_23"]["ic"][k])
            t_wr_is = float(rt["IS_16_23"]["t3_wr"][k])
            t_ic_oos = float(rt["OOS_24_26"]["ic"][k])
            t_wr_oos = float(rt["OOS_24_26"]["t3_wr"][k])

            p_ic_is = float(p_comm["IS_16_23"]["ic"][k])
            p_wr_is = float(p_comm["IS_16_23"]["t3_wr"][k])
            p_ic_oos = float(p_comm["OOS_24_26"]["ic"][k])
            p_wr_oos = float(p_comm["OOS_24_26"]["t3_wr"][k])
            c_ic_is = float(c_comm["IS_16_23"]["ic"][k])
            c_wr_is = float(c_comm["IS_16_23"]["t3_wr"][k])

            syn_vs_pair_ic_is = t_ic_is - p_ic_is
            syn_vs_pair_wr_is = t_wr_is - p_wr_is
            syn_vs_pair_ic_oos = t_ic_oos - p_ic_oos
            syn_vs_pair_wr_oos = t_wr_oos - p_wr_oos

            n_srcs = len({ca["source"], cb["source"], cc["source"]})
            tri_rows.append({
                "idx_a": ia,
                "idx_b": ib,
                "idx_c": ic,
                "factor_a": ca["factor"],
                "factor_b": cb["factor"],
                "factor_c": cc["factor"],
                "pair_op_is": bop,
                "triple_op_is": best_top,
                "sources": f"{ca['source']}+{cb['source']}+{cc['source']}",
                "n_distinct_sources": n_srcs,
                "strict_industry_agnostic": bool(ca["strict_industry_agnostic"] and cb["strict_industry_agnostic"] and cc["strict_industry_agnostic"]),
                "n_is1623": int(rt["IS_16_23"]["n"][k]),
                "n_oos2426": int(rt["OOS_24_26"]["n"][k]),
                "pair_ic_is": round(p_ic_is, 4),
                "pair_t3wr_is": round(p_wr_is, 1),
                "c_ic_is": round(c_ic_is, 4),
                "triple_ic_is1623": round(t_ic_is, 4),
                "triple_t3wr_is1623": round(t_wr_is, 1),
                "triple_t3ret_is1623": round(float(rt["IS_16_23"]["t3_ret"][k]), 2),
                "triple_t1wr_is1623": round(float(rt["IS_16_23"]["t1_wr"][k]), 1),
                "triple_t1ret_is1623": round(float(rt["IS_16_23"]["t1_ret"][k]), 2),
                "triple_ic_is1624": round(float(rt["IS_16_24"]["ic"][k]), 4),
                "triple_t3wr_is1624": round(float(rt["IS_16_24"]["t3_wr"][k]), 1),
                "triple_t1ret_is1624": round(float(rt["IS_16_24"]["t1_ret"][k]), 2),
                "triple_ic_oos2426": round(t_ic_oos, 4),
                "triple_t3wr_oos2426": round(t_wr_oos, 1),
                "triple_t3ret_oos2426": round(float(rt["OOS_24_26"]["t3_ret"][k]), 2),
                "triple_t1wr_oos2426": round(float(rt["OOS_24_26"]["t1_wr"][k]), 1),
                "triple_t1ret_oos2426": round(float(rt["OOS_24_26"]["t1_ret"][k]), 2),
                "triple_ic_oos2526": round(float(rt["OOS_25_26"]["ic"][k]), 4),
                "triple_t3wr_oos2526": round(float(rt["OOS_25_26"]["t3_wr"][k]), 1),
                "triple_t1ret_oos2526": round(float(rt["OOS_25_26"]["t1_ret"][k]), 2),
                "triple_ic_full": round(float(rt["FULL_10Y"]["ic"][k]), 4),
                "triple_t3wr_full": round(float(rt["FULL_10Y"]["t3_wr"][k]), 1),
                "triple_t3ret_full": round(float(rt["FULL_10Y"]["t3_ret"][k]), 2),
                "triple_t1wr_full": round(float(rt["FULL_10Y"]["t1_wr"][k]), 1),
                "triple_t1ret_full": round(float(rt["FULL_10Y"]["t1_ret"][k]), 2),
                "syn_vs_pair_ic_is": round(syn_vs_pair_ic_is, 4),
                "syn_vs_pair_t3wr_is": round(syn_vs_pair_wr_is, 2),
                "syn_vs_pair_ic_oos": round(syn_vs_pair_ic_oos, 4),
                "syn_vs_pair_t3wr_oos": round(syn_vs_pair_wr_oos, 2),
                "triple_beats_pair_is_and_oos": bool(syn_vs_pair_ic_is > 0.0 and syn_vs_pair_wr_is >= 0.0 and syn_vs_pair_ic_oos > 0.0 and syn_vs_pair_wr_oos >= 0.0),
            })

    df_tri = pd.DataFrame(tri_rows)
    df_tri["is_score"] = (
        df_tri["triple_ic_is1623"].fillna(0.0) * 3.0
        + df_tri["syn_vs_pair_ic_is"].clip(-0.05, 0.15).fillna(0.0) * 3.5
        + df_tri["triple_t3wr_is1623"].fillna(50.0) * 0.02
        + df_tri["triple_t1ret_is1623"].clip(-5.0, 20.0).fillna(0.0) * 0.03
        + df_tri["n_distinct_sources"].astype(float) * 0.05
    )
    df_tri = df_tri.sort_values("is_score", ascending=False).reset_index(drop=True)
    df_tri.to_csv(OUT_DIR / "triple_5000_synergy_leaderboard.csv", index=False, encoding="utf-8-sig")

    # Export industry-agnostic audit JSON for all 160 factors
    (OUT_DIR / "factors_160_industry_agnostic_audit.json").write_text(json.dumps(cat, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[Layer 2 Done] {len(df_tri)} triples | beats_pair_IS_and_OOS={int(df_tri['triple_beats_pair_is_and_oos'].sum())} "
        f"| agnostic={int(df_tri['strict_industry_agnostic'].sum())} | total_sec={time.time()-t0:.1f}s | RSS={rss_mb()} MB",
        flush=True,
    )
    print("\n=== Top 12 Industry-Agnostic IS+OOS Pair Dark Horses (non-banned) ===")
    show_p = df_pairs[df_pairs["strict_industry_agnostic"] & df_pairs["is_and_oos_dark_horse"] & (df_pairs["n_is1623"] >= 40)].head(12)
    print(show_p[["factor_a", "factor_b", "src_a", "src_b", "best_op_is", "pair_ic_is1623", "synergy_ic_is", "pair_t3wr_is1623", "synergy_t3wr_is", "pair_ic_oos2426", "pair_t3wr_oos2426", "pair_t1ret_oos2426"]].to_string(index=False))

    print("\n=== Top 12 Industry-Agnostic Nonlinear Triples (sorted by IS) ===")
    show_t = df_tri[df_tri["strict_industry_agnostic"] & (df_tri["n_is1623"] >= 40)].head(12)
    print(show_t[["factor_a", "factor_b", "factor_c", "triple_op_is", "sources", "triple_ic_is1623", "triple_t3wr_is1623", "triple_t1ret_is1623", "triple_ic_oos2426", "triple_t3wr_oos2426", "triple_t1wr_oos2426", "triple_t1ret_oos2426"]].to_string(index=False))


if __name__ == "__main__":
    main()
