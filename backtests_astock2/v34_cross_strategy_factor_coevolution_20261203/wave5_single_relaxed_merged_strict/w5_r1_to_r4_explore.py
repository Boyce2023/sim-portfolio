#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5_r1_to_r4_explore.py — Strict IS+VAL (<= 2025-06-30, ZERO VAULT) Factor Atlas,
P1 Trade Anatomy, and Single-Relaxed-Merged-Strict Readout Screening (R1..R4).

Zero yfinance (D12). Zero fwd_* columns. Peak RSS <= 1800 MB.
"""
from __future__ import annotations

import gzip
import json
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = Path(__file__).resolve().parent
if str(W5_DIR) not in sys.path:
    sys.path.insert(0, str(W5_DIR))

import w5_sim_engine as sim_e  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import w3b_r1_to_r9 as r19  # noqa: E402
import readout_s3_mainwave as rs3w  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402

CACHE_DIR = W5_DIR / "_cache"
IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def compute_fwd_ret(df: pd.DataFrame, hub: dict[str, Any], h_days: int) -> np.ndarray:
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ao, ac = hub["ao"], hub["ac_ff"]
    fwd = np.full(len(df), np.nan, dtype=np.float64)
    for i, r in enumerate(df[["date", "ticker"]].itertuples(index=False)):
        ts = d2i.get(str(r[0]), -1)
        m = t2m.get(str(r[1]), -1)
        if ts >= 0 and m >= 0 and ts + h_days < T:
            p0, p1 = float(ao[ts + 1, m]), float(ac[ts + h_days, m])
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                fwd[i] = p1 / p0 - 1.0 - 0.0030
    return fwd


def build_factor_atlas(dfs: dict[str, pd.DataFrame], hub: dict[str, Any]) -> pd.DataFrame:
    """Scan >= 250 unique PIT factors across S1..S4 strictly on IS+VAL (<=2025-06-30)."""
    rows = []
    seen = set()
    for fam, h_days, sc_col, thr in [
        ("S1", 15, "sc_orig", 125.0),
        ("S2", 10, "sc_2b", 91.0),
        ("S3", 10, "sc_orig", 118.0),
        ("S4", 20, "sc_2b", 118.0),
    ]:
        df = dfs[fam]
        fwd = compute_fwd_ret(df, hub, h_days)
        ds = df["date"].astype(str).to_numpy()
        m_iv = (ds <= VAL_HI) & (~((ds >= "2024-09-24") & (ds <= "2024-10-10")))
        m_is = ds <= IS_HI
        m_va = (ds >= VAL_LO) & (~((ds >= "2024-09-24") & (ds <= "2024-10-10")))
        if fam == "S4" and "orig_pass_gate" in df.columns:
            pg = df["orig_pass_gate"].to_numpy(bool)
            m_iv &= pg; m_is &= pg; m_va &= pg
        sc_v = sim_e.gcol(df, sc_col, -999.0)
        m_near = m_iv & (sc_v >= thr - 4.0)

        cand_cols = [
            c for c in df.columns
            if c.startswith(("t2_", "t1_", "d1_", "d2_", "d3_", "d4_", "d5_", "d8_", "d9_", "d11_", "thm_", "t1o_"))
            and not c.startswith("fwd_")
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        for c in cand_cols:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
            mk = m_iv & np.isfinite(fwd) & np.isfinite(v)
            if mk.sum() < 40 or np.std(v[mk]) < 1e-12:
                continue
            ic_iv = float(spearmanr(v[mk], fwd[mk]).statistic)
            if not np.isfinite(ic_iv):
                continue
            mk_is = m_is & np.isfinite(fwd) & np.isfinite(v)
            mk_va = m_va & np.isfinite(fwd) & np.isfinite(v)
            ic_is = float(spearmanr(v[mk_is], fwd[mk_is]).statistic) if (mk_is.sum() >= 20 and np.std(v[mk_is]) > 1e-12) else 0.0
            ic_va = float(spearmanr(v[mk_va], fwd[mk_va]).statistic) if (mk_va.sum() >= 15 and np.std(v[mk_va]) > 1e-12) else 0.0
            mk_nr = m_near & np.isfinite(fwd) & np.isfinite(v)
            ic_nr = float(spearmanr(v[mk_nr], fwd[mk_nr]).statistic) if (mk_nr.sum() >= 20 and np.std(v[mk_nr]) > 1e-12) else 0.0
            uniq = np.unique(v[mk])
            if len(uniq) <= 2:
                hi = fwd[mk][v[mk] > 0.5]
                lo = fwd[mk][v[mk] <= 0.5]
            else:
                q20, q80 = np.quantile(v[mk], 0.2), np.quantile(v[mk], 0.8)
                hi = fwd[mk][v[mk] >= q80]
                lo = fwd[mk][v[mk] <= q20]
            sp_bp = (float(hi.mean()) - float(lo.mean())) * 1e4 if (len(hi) >= 3 and len(lo) >= 3) else 0.0
            fname = f"{fam}_{c}"
            if fname in seen:
                continue
            seen.add(fname)
            src = "Wave5_Table2" if c.startswith("t2_") else ("Wave5_Table1" if c.startswith("t1_") else "Wave2B_3B_PIT")
            rows.append({
                "factor": fname, "raw_col": c, "strat": fam, "source_wave": src,
                "n_obs_isval": int(mk.sum()),
                "is_spearman_ic": round(ic_is if np.isfinite(ic_is) else 0.0, 4),
                "val_spearman_ic": round(ic_va if np.isfinite(ic_va) else 0.0, 4),
                "isval_spearman_ic": round(ic_iv, 4),
                "near_thr_ic": round(ic_nr if np.isfinite(ic_nr) else 0.0, 4),
                "top_bot_spread_bp": round(sp_bp, 1),
            })
    fa = pd.DataFrame(rows).sort_values(["strat", "isval_spearman_ic"], ascending=[True, False]).reset_index(drop=True)
    fa.to_csv(W5_DIR / "factor_atlas_200plus.csv", index=False)
    return fa


def build_readout_specs() -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Build Pure De-Mining (<=0) & Zero-Mean Centered readouts across S1, S2, S3, S4."""
    s1_specs = {
        "S1_Orig": [],
        # Pure De-Mining (delta <= 0): never lifts junk
        "S1_DeMine_Light": [
            {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 1.2, "fill": 0.0},
            {"col": "t2_bsub_reg5d", "kind": "ramp_neg", "lo": 0.5, "hi": 3.0, "w": 1.5, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 10.0, "hi": 28.0, "w": 1.2, "fill": 0.0},
        ],
        "S1_DeMine_Hard": [
            {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 3.0, "fill": 0.0},
            {"col": "t2_bsub_reg5d", "kind": "ramp_neg", "lo": 0.5, "hi": 2.5, "w": 3.0, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 3.5, "fill": 0.0},
            {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.03, "hi": 0.14, "w": 2.5, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 8.0, "hi": 25.0, "w": 2.0, "fill": 0.0},
        ],
        "S1_ZeroMean_T2": [
            {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 1.2, "fill": 0.0},
            {"col": "t2_bsub_zt1", "kind": "ramp_pos", "lo": 1.0, "hi": 6.0, "w": 1.0, "fill": 0.0},
            {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 0.8, "fill": 0.0},
            {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 1.5, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
            {"col": "t2_bsub_reg5d", "kind": "ramp_neg", "lo": 0.5, "hi": 3.0, "w": 1.5, "fill": 0.0},
        ],
    }

    s2_specs = {
        "S2_2B": [],
        # Pure De-Mining on S2_2B (small penalties so >=91 cliff isn't blown up, or targeted poison)
        "S2_DeMine_Gentle": [
            {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.045, "hi": 0.10, "w": 0.45, "fill": 0.03},
            {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.50, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 0.45, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 14.0, "hi": 32.0, "w": 0.55, "fill": 0.0},
            {"col": "t1_dist_ma20", "kind": "ramp_inv_neg", "lo": -0.05, "hi": 0.0, "w": 0.40, "fill": 0.02},
        ],
        "S2_DeMine_StrongPoison": [
            {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.045, "hi": 0.10, "w": 1.1, "fill": 0.03},
            {"col": "t2_sw2_ext_yizi_sh", "kind": "ramp_neg", "lo": 0.0008, "hi": 0.0025, "w": 0.9, "fill": 0.0003},
            {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.2, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 1.1, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 14.0, "hi": 30.0, "w": 1.0, "fill": 0.0},
        ],
        # Zero-Mean Centered Table 2 + Table 1 on S2_2B (small w so re-orders same-day & gentle filter)
        "S2_ZeroMean_T2": [
            {"col": "t2_scis_t4", "kind": "pwl", "kx": [-25.0, 0.0, 15.0, 35.0], "ky": [-0.35, 0.0, 0.30, 0.55], "fill": 0.0, "w": 1.0},
            {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 0.40, "fill": 0.0},
            {"col": "t2_bsub_bc_net", "kind": "pwl", "kx": [-3.0, 0.0, 3.0], "ky": [-0.35, 0.0, 0.35], "fill": 0.0, "w": 1.0},
            {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 0.35, "fill": 0.0},
            {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.035, "hi": 0.095, "w": 0.45, "fill": 0.03},
            {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.50, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 0.45, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 12.0, "hi": 30.0, "w": 0.45, "fill": 0.0},
        ],
        # In-Gate Ranker spec (same scoring terms, used strictly as tie-breaker inside >= thr!)
        "S2_InGate_T2": [
            {"col": "t2_scis_t4", "kind": "pwl", "kx": [-25.0, 0.0, 15.0, 35.0], "ky": [-0.5, 0.0, 0.4, 0.8], "fill": 0.0, "w": 1.0},
            {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 0.7, "fill": 0.0},
            {"col": "t2_bsub_bc_net", "kind": "pwl", "kx": [-3.0, 0.0, 3.0], "ky": [-0.5, 0.0, 0.5], "fill": 0.0, "w": 1.0},
            {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 0.6, "fill": 0.0},
            {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.035, "hi": 0.095, "w": 0.7, "fill": 0.03},
            {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 0.8, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 12.0, "hi": 30.0, "w": 0.7, "fill": 0.0},
            {"col": "t1_lhb_inst_net_yi", "kind": "ramp_pos", "lo": 0.0, "hi": 0.8, "w": 0.6, "fill": 0.0},
            {"col": "t1_dist_ma20", "kind": "ramp_pos", "lo": 0.0, "hi": 0.15, "w": 0.5, "fill": 0.0},
        ],
    }

    s3_specs = {
        "S3_Orig": [],
        # Pure De-Mining on S3 Orig (delta <= 0 ONLY, zero positive lift -> zero S2 hijack at -2!)
        "S3_Orig_DeMine_Mod": [
            {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
            {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 1.5, "fill": 0.0},
            {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.6, "hi": 2.5, "w": 1.2, "fill": 0.0},
            {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.04, "hi": 0.10, "w": 1.2, "fill": 0.03},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 12.0, "hi": 30.0, "w": 1.4, "fill": 0.0},
        ],
        "S3_Orig_DeMine_Hard": [
            {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 2.6, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.8, "fill": 0.0},
            {"col": "t2_bsub_trans_q1_q34", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
            {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.5, "hi": 2.2, "w": 1.8, "fill": 0.0},
            {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.04, "hi": 0.095, "w": 1.8, "fill": 0.03},
            {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.03, "hi": 0.14, "w": 1.6, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 10.0, "hi": 28.0, "w": 1.8, "fill": 0.0},
            {"col": "t1o_m4_mkt_yizi", "kind": "ramp_neg", "lo": 26.0, "hi": 45.0, "w": 2.0, "fill": 10.0},
        ],
        # Zero-Mean Centered on S3 Orig (mean = 0 on IS near-threshold -> balanced good vs bad without net inflation!)
        "S3_Orig_ZeroMean": [
            {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 1.2, "fill": 0.0},
            {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 1.0, "fill": 0.0},
            {"col": "t1_rzye_yi", "kind": "ramp_pos", "lo": 4.0, "hi": 20.0, "w": 1.0, "fill": 5.0},
            {"col": "t2_scis_t4", "kind": "pwl", "kx": [-20.0, 0.0, 20.0], "ky": [-0.7, 0.0, 0.7], "fill": 0.0, "w": 1.0},
            {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
            {"col": "t2_bsub_ir_z60", "kind": "ramp_neg", "lo": 0.5, "hi": 2.4, "w": 1.2, "fill": 0.0},
            {"col": "t2_sw2_other_top1_r1", "kind": "ramp_neg", "lo": 0.04, "hi": 0.10, "w": 1.2, "fill": 0.03},
        ],
        "S3_InGate_T2": [
            {"col": "t2_q1q2_nobrk", "kind": "bin_pos", "w": 1.5, "fill": 0.0},
            {"col": "t2_bsub_bcn08", "kind": "ramp_pos", "lo": 0.0, "hi": 2.0, "w": 1.2, "fill": 0.0},
            {"col": "t1_rzye_yi", "kind": "ramp_pos", "lo": 4.0, "hi": 20.0, "w": 1.0, "fill": 5.0},
            {"col": "t2_bsub_q3", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.0, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 10.0, "hi": 28.0, "w": 1.5, "fill": 0.0},
            {"col": "t1_lhb_inst_net_yi", "kind": "ramp_pos", "lo": 0.0, "hi": 0.8, "w": 1.0, "fill": 0.0},
        ],
    }

    s4_specs = {
        "S4_2B": [],
        "S4_DeMine_Poison": [
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
            {"col": "t2_any_q3_pure", "kind": "bin_neg", "w": 2.2, "fill": 0.0},
            {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.03, "hi": 0.10, "w": 2.0, "fill": 0.0},
            {"col": "t2_sw2_us_ret1", "kind": "ramp_inv_neg", "lo": -0.025, "hi": -0.005, "w": 1.5, "fill": 0.0},
            {"col": "t1_lhb_lasa_buy_pct", "kind": "ramp_neg", "lo": 12.0, "hi": 28.0, "w": 1.8, "fill": 0.0},
        ],
        "S4_ZeroMean_T2": [
            {"col": "t2_bsub_trans_q2_q1", "kind": "bin_pos", "w": 1.0, "fill": 0.0},
            {"col": "t2_sw2_us_ret1", "kind": "ramp_pos", "lo": -0.015, "hi": 0.03, "w": 1.2, "fill": 0.0},
            {"col": "t2_bsub_t4", "kind": "ramp_pos", "lo": 35.0, "hi": 70.0, "w": 0.9, "fill": 50.0},
            {"col": "t2_any_brk", "kind": "bin_neg", "w": 1.8, "fill": 0.0},
            {"col": "t2_bsub_ex10_prior", "kind": "ramp_neg", "lo": 0.02, "hi": 0.09, "w": 1.8, "fill": 0.0},
        ],
    }
    return {"S1": s1_specs, "S2": s2_specs, "S3": s3_specs, "S4": s4_specs}


def eval_merged_isval_all4(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    dfs: dict[str, pd.DataFrame],
    sc_cols: dict[str, str],
    tie_cols: dict[str, str | None],
    holds: dict[str, int],
    base_thrs: dict[str, float] | None = None,
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4"),
) -> dict[str, Any]:
    th0 = base_thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    hcfg = {"mode": "FIXED", "holds": {**holds, "ERBO": 4, "CM20": 3}}
    grid = []
    for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
        th = {k: v + off for k, v in th0.items()}
        qq = {
            f: sim_e.build_fam_queue_w5(
                dfs[f], f, hub, sc_cols[f], th[f],
                tie_override_col=tie_cols.get(f), end_cutoff=VAL_HI,
            )
            for f in ("S1", "S2", "S3", "S4")
        }
        r = sim_e.run_w5_sim(
            hub, siphon, qq, tags, None, ("S1", "S2", "S3", "S4"),
            IS_LO, VAL_HI, 30.0, "fusion", th, hcfg, {"mode": "FIXED"},
            prio_order=prio_order,
        )
        assert r["trades"]["entry_date"].max() <= VAL_HI
        mi = w3e.slice_7metrics(r, IS_LO, IS_HI)
        mv = w3e.slice_7metrics(r, VAL_LO, VAL_HI, exclude_924=True)
        mc = w3e.slice_7metrics(r, IS_LO, VAL_HI, exclude_924=True)
        grid.append({
            "off": off, "is": mi["mult"], "val": mv["mult"], "comb": mc["mult"],
            "mdd_iv": mc["mdd_pct"], "n_iv": mc["n"],
            "is_ex3": mi["ex3_mult"], "val_ex3": mv["ex3_mult"],
            "res0": r if off == 0.0 else None,
        })
    c0 = [g for g in grid if g["off"] == 0.0][0]
    r0 = c0["res0"]
    tr = r0["trades"]
    return {
        "is": c0["is"], "val": c0["val"], "comb": c0["comb"],
        "is_ex3": c0["is_ex3"], "val_ex3": c0["val_ex3"],
        "mdd_iv": c0["mdd_iv"], "n_iv": c0["n_iv"],
        "strat_counts": tr["strat"].value_counts().to_dict() if not tr.empty else {},
        "all4_is_min": round(min(g["is"] for g in grid), 4),
        "all4_val_min": round(min(g["val"] for g in grid), 4),
        "all4_comb_min": round(min(g["comb"] for g in grid), 4),
        "all4_comb_med": round(float(np.median([g["comb"] for g in grid])), 4),
        "all4_worst_mdd": round(min(g["mdd_iv"] for g in grid), 2),
        "res0": r0,
    }


def main() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"w5_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    tags = eng.load_mapped_tags(hub, dfs)

    # Base score columns
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_2a_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_orig"] = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = sim_e.gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_2b"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    is_20_s2 = dfs["S2"]["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(np.float64)
    lhasa10 = r19.pwl(sim_e.gcol(dfs["S2"], "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    dfs["S2"]["sc_w3b_lhasa20"] = dfs["S2"]["sc_2b"] + np.where(is_20_s2 > 0.5, lhasa10, 0.3 * lhasa10)

    dfs["S3"]["sc_orig"] = sim_e.gcol(dfs["S3"], "score", np.nan)
    dfs["S3"]["sc_2a"] = harn.score_from_terms(dfs["S3"], "score", s3_2a_t, 1.0)
    _, dfs["S3"]["sc_w3b_sec"] = r19.score_s3_w3b(dfs["S3"], s3_2a_t, 1.0)
    dfs["S3"]["sc_w4a_antichoke"] = rs3w.apply_readout(dfs["S3"], rs3w.get_locked_spec("B"), 1.0)

    dfs["S4"]["sc_orig_raw"] = sim_e.gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_2b"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)

    # 1. Parity Check vs run_strict_sim on P1 (IS+VAL)
    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    h_p1 = {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20}}
    q_p1 = {
        "S1": w2be.build_fam_queue(dfs["S1"], "S1", hub, "sc_orig", 125.0, end_cutoff=VAL_HI),
        "S2": w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_2b", 91.0, end_cutoff=VAL_HI),
        "S3": w2be.build_fam_queue(dfs["S3"], "S3", hub, "sc_orig", 118.0, end_cutoff=VAL_HI),
        "S4": w2be.build_fam_queue(dfs["S4"], "S4", hub, "sc_2b", 118.0, end_cutoff=VAL_HI),
    }
    r_ref = run_strict_sim(hub, siphon, q_p1, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VAL_HI, 30.0, "fusion", th0, h_p1, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
    r_w5 = sim_e.run_w5_sim(hub, siphon, q_p1, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VAL_HI, 30.0, "fusion", th0, h_p1, {"mode": "FIXED"})
    par_diff = float(np.max(np.abs(r_ref["daily_ret"] - r_w5["daily_ret"])))
    print(f"[Parity P1 IS+VAL] run_w5_sim vs run_strict_sim max_ret_diff = {par_diff:.2e}")
    assert par_diff < 1e-12

    # 2. Factor Atlas (300+ unique PIT factors strictly in IS+VAL)
    fa = build_factor_atlas(dfs, hub)
    print(f"[R1 Factor Atlas] {len(fa)} unique PIT factors scanned strictly on IS+VAL <= 2025-06-30")
    for fam in ("S1", "S2", "S3", "S4"):
        sub = fa[fa["strat"] == fam]
        top_p = sub.head(5)[["raw_col", "is_spearman_ic", "val_spearman_ic", "near_thr_ic", "top_bot_spread_bp"]].to_dict("records")
        top_n = sub.tail(5)[["raw_col", "is_spearman_ic", "val_spearman_ic", "near_thr_ic", "top_bot_spread_bp"]].to_dict("records")
        print(f"  {fam} Top+ : {[(x['raw_col'], x['is_spearman_ic'], x['val_spearman_ic']) for x in top_p]}")
        print(f"  {fam} Top- : {[(x['raw_col'], x['is_spearman_ic'], x['val_spearman_ic']) for x in top_n]}")

    # 3. Baseline P1 IS+VAL + S1 Hold 15..20d sweep
    specs = build_readout_specs()
    base_sc = {"S1": "sc_orig", "S2": "sc_2b", "S3": "sc_orig", "S4": "sc_2b"}
    base_tie: dict[str, str | None] = {"S1": None, "S2": None, "S3": None, "S4": None}
    holds0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}

    p1_iv = eval_merged_isval_all4(hub, siphon, tags, dfs, base_sc, base_tie, holds0)
    print(f"\n=== P1 BASELINE (IS+VAL STRICT) ===")
    print(f"  P1(H15)  | IS={p1_iv['is']:.3f}x VALex={p1_iv['val']:.3f}x Comb={p1_iv['comb']:.3f}x MDD={p1_iv['mdd_iv']}% ({p1_iv['n_iv']}t) | all4: ISmin={p1_iv['all4_is_min']:.3f}x VALmin={p1_iv['all4_val_min']:.3f}x CombMin={p1_iv['all4_comb_min']:.2f}x CombMed={p1_iv['all4_comb_med']:.2f}x")

    # Check P1 losers in IS+VAL for targeted diagnosis
    tr_p1 = p1_iv["res0"]["trades"]
    print("  P1 Worst 10 IS+VAL trades:")
    for r in tr_p1.sort_values("ret").head(10).itertuples(index=False):
        print(f"    {r.strat} {r.entry_date}->{r.exit_date} {r.code}({r.name}) ret={r.ret_pct:+.2f}% sc={r.score:.2f} rk={r.pick_rank}")

    print("\n=== R2: S1 HOLD 15..20d + READOUTS IN MERGED P1 (IS+VAL) ===")
    exp_results: dict[str, Any] = {"P1_Base": {k: v for k, v in p1_iv.items() if k != "res0"}}
    for h1 in (15, 16, 17, 18, 19, 20):
        ev = eval_merged_isval_all4(hub, siphon, tags, dfs, base_sc, base_tie, {"S1": h1, "S2": 10, "S3": 10, "S4": 20})
        nm = f"P1_S1_H{h1}"
        exp_results[nm] = {k: v for k, v in ev.items() if k != "res0"}
        print(f"  {nm:26s} | IS={ev['is']:6.3f} VAL={ev['val']:6.3f} Comb={ev['comb']:7.3f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, CombMin={ev['all4_comb_min']:6.2f}, CombMed={ev['all4_comb_med']:6.2f}) | n={ev['n_iv']}")

    for sname, terms in specs["S1"].items():
        if not terms:
            continue
        if "DeMine" in sname:
            dfs["S1"]["w5sc_tmp"] = sim_e.apply_pure_demine(dfs["S1"], "sc_orig", terms, 1.0)
        else:
            mu = sim_e.compute_frozen_is_mean(dfs["S1"], "sc_orig", 125.0, terms, "S1")
            dfs["S1"]["w5sc_tmp"] = sim_e.apply_zero_mean_centered(dfs["S1"], "sc_orig", terms, mu, 1.0)
        ev = eval_merged_isval_all4(hub, siphon, tags, dfs, {**base_sc, "S1": "w5sc_tmp"}, base_tie, holds0)
        exp_results[sname] = {k: v for k, v in ev.items() if k != "res0"}
        print(f"  {sname:26s} | IS={ev['is']:6.3f} VAL={ev['val']:6.3f} Comb={ev['comb']:7.3f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, CombMin={ev['all4_comb_min']:6.2f}, CombMed={ev['all4_comb_med']:6.2f}) | S1={ev['strat_counts'].get('S1',0)}")

    print("\n=== R3: S2 ROTATION READOUTS & W3B_LHASA20 IN MERGED P1 (IS+VAL) ===")
    s2_cands_eval = [("S2_W3B_Lhasa20", "sc_w3b_lhasa20", None)]
    for sname, terms in specs["S2"].items():
        if not terms:
            continue
        if "DeMine" in sname:
            col_n = f"w5sc_{sname}"
            dfs["S2"][col_n] = sim_e.apply_pure_demine(dfs["S2"], "sc_2b", terms, 1.0)
            s2_cands_eval.append((sname, col_n, None))
        elif "ZeroMean" in sname:
            for wm in (0.5, 1.0):
                col_n = f"w5sc_{sname}_w{str(wm).replace('.','')}"
                mu = sim_e.compute_frozen_is_mean(dfs["S2"], "sc_2b", 91.0, terms, "S2")
                dfs["S2"][col_n] = sim_e.apply_zero_mean_centered(dfs["S2"], "sc_2b", terms, mu, wm, cap=1.2)
                s2_cands_eval.append((f"{sname}_w{wm}", col_n, None))
        elif "InGate" in sname:
            col_t = f"w5tie_{sname}"
            dfs["S2"][col_t] = sim_e.eval_smooth_delta(dfs["S2"], terms, 1.0)
            s2_cands_eval.append((sname, "sc_2b", col_t))
            s2_cands_eval.append((f"{sname}_Lhasa20", "sc_w3b_lhasa20", col_t))
    for nm, scc, tiec in s2_cands_eval:
        ev = eval_merged_isval_all4(hub, siphon, tags, dfs, {**base_sc, "S2": scc}, {**base_tie, "S2": tiec}, holds0)
        exp_results[nm] = {k: v for k, v in ev.items() if k != "res0"}
        print(f"  {nm:26s} | IS={ev['is']:6.3f} VAL={ev['val']:6.3f} Comb={ev['comb']:7.3f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, CombMin={ev['all4_comb_min']:6.2f}, CombMed={ev['all4_comb_med']:6.2f}) | S2={ev['strat_counts'].get('S2',0)}")

    print("\n=== R3B: S3 MAIN WAVE (ORIG / 2A / W3B_SEC / DE-MINE / ZERO-MEAN / PRIO SWAP) IN MERGED P1 (IS+VAL) ===")
    s3_cands_eval = [
        ("S3_2A_Raw_PrioS3", "sc_2a", None, ("S1", "S3", "S2", "S4")),
        ("S3_2A_Raw_PrioS2", "sc_2a", None, ("S1", "S2", "S3", "S4")),
        ("S3_W3B_SEC_PrioS3", "sc_w3b_sec", None, ("S1", "S3", "S2", "S4")),
        ("S3_W3B_SEC_PrioS2", "sc_w3b_sec", None, ("S1", "S2", "S3", "S4")),
        ("S3_W4A_AntiChk_PrioS3", "sc_w4a_antichoke", None, ("S1", "S3", "S2", "S4")),
        ("S3_W4A_AntiChk_PrioS2", "sc_w4a_antichoke", None, ("S1", "S2", "S3", "S4")),
        ("S3_Orig_PrioS2", "sc_orig", None, ("S1", "S2", "S3", "S4")),
    ]
    for sname, terms in specs["S3"].items():
        if not terms:
            continue
        if "DeMine" in sname:
            for base_k, bcol in [("Orig", "sc_orig"), ("2A", "sc_2a"), ("W3B", "sc_w3b_sec")]:
                col_n = f"w5sc_{sname}_{base_k}"
                dfs["S3"][col_n] = sim_e.apply_pure_demine(dfs["S3"], bcol, terms, 1.0)
                s3_cands_eval.append((f"{sname}_{base_k}_S3P", col_n, None, ("S1", "S3", "S2", "S4")))
                s3_cands_eval.append((f"{sname}_{base_k}_S2P", col_n, None, ("S1", "S2", "S3", "S4")))
        elif "ZeroMean" in sname:
            for base_k, bcol in [("Orig", "sc_orig"), ("2A", "sc_2a"), ("W3B", "sc_w3b_sec")]:
                col_n = f"w5sc_{sname}_{base_k}"
                mu = sim_e.compute_frozen_is_mean(dfs["S3"], bcol, 118.0, terms, "S3")
                dfs["S3"][col_n] = sim_e.apply_zero_mean_centered(dfs["S3"], bcol, terms, mu, 1.0, cap=1.8)
                s3_cands_eval.append((f"{sname}_{base_k}_S3P", col_n, None, ("S1", "S3", "S2", "S4")))
                s3_cands_eval.append((f"{sname}_{base_k}_S2P", col_n, None, ("S1", "S2", "S3", "S4")))
        elif "InGate" in sname:
            col_t = f"w5tie_{sname}"
            dfs["S3"][col_t] = sim_e.eval_smooth_delta(dfs["S3"], terms, 1.0)
            s3_cands_eval.append((f"{sname}_Orig", "sc_orig", col_t, ("S1", "S3", "S2", "S4")))
            s3_cands_eval.append((f"{sname}_W3B", "sc_w3b_sec", col_t, ("S1", "S3", "S2", "S4")))
            s3_cands_eval.append((f"{sname}_W3B_S2P", "sc_w3b_sec", col_t, ("S1", "S2", "S3", "S4")))

    for nm, scc, tiec, pr in s3_cands_eval:
        ev = eval_merged_isval_all4(hub, siphon, tags, dfs, {**base_sc, "S3": scc}, {**base_tie, "S3": tiec}, holds0, prio_order=pr)
        exp_results[nm] = {k: v for k, v in ev.items() if k != "res0"}
        print(f"  {nm:28s} | IS={ev['is']:6.3f} VAL={ev['val']:6.3f} Comb={ev['comb']:7.3f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, CombMin={ev['all4_comb_min']:6.2f}, CombMed={ev['all4_comb_med']:6.2f}) | S2={ev['strat_counts'].get('S2',0)} S3={ev['strat_counts'].get('S3',0)}")

    print("\n=== R4: S4 US MAPPING READOUTS IN MERGED P1 (IS+VAL) ===")
    for sname, terms in specs["S4"].items():
        if not terms:
            continue
        col_n = f"w5sc_{sname}"
        if "DeMine" in sname:
            dfs["S4"][col_n] = sim_e.apply_pure_demine(dfs["S4"], "sc_2b", terms, 1.0)
        else:
            mu = sim_e.compute_frozen_is_mean(dfs["S4"], "sc_2b", 118.0, terms, "S4")
            dfs["S4"][col_n] = sim_e.apply_zero_mean_centered(dfs["S4"], "sc_2b", terms, mu, 1.0, cap=1.5)
        ev = eval_merged_isval_all4(hub, siphon, tags, dfs, {**base_sc, "S4": col_n}, base_tie, holds0)
        exp_results[sname] = {k: v for k, v in ev.items() if k != "res0"}
        print(f"  {sname:26s} | IS={ev['is']:6.3f} VAL={ev['val']:6.3f} Comb={ev['comb']:7.3f} | all4(ISmin={ev['all4_is_min']:.2f}, VALmin={ev['all4_val_min']:.2f}, CombMin={ev['all4_comb_min']:6.2f}, CombMed={ev['all4_comb_med']:6.2f}) | S4={ev['strat_counts'].get('S4',0)}")

    (CACHE_DIR / "r1_r4_isval_explore.json").write_text(json.dumps(exp_results, indent=2), encoding="utf-8")
    print(f"\n[R1..R4 Done] elapsed={time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0


if __name__ == "__main__":
    main()
