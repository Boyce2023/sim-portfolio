#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_v4_seal_engine.py
V4-S2-STAGE8_GRAND_SEAL Unified Causal Simulation Engine & 100% Neutral Pillar Cache.
Integrates:
  - L0: 100% Industry-Neutralized W2A 8 sub-pillars (zero is_tmt hardcoding) + W1A + W1B + PM + W6 + IndRep95
  - L1: Neutral W2B cross-source pillars (w2b_heat_3l, w2b_ir_anti) + Step 1 IS Pair/Triple synergies
  - L2: Neutral Nonlinear Inverted-U Bell sweet-zone composite + Step 1 Bell Triples (nl08/nl09)
  - L3: Wave 9 Earnings Calendar Anchors (April Guillotine 03-25..04-30 + Oct Valuation Switch 10-10..11-10)
  - L4: Wave 10 Microstructure Execution (Board-differentiated 09:25 Sweet-Gap, MA30 trend shield, Anti-Churn Swap)
  - L5: shared_audit_engine/pit_kill_switch_v4.py 12-rule HARD_KILL causal pre-entry filter

ZERO akshare, ZERO yfinance, all SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S2_ROOT = REFINERY / "s2_subbeta_rotation"
FRONTIER_DIR = S2_ROOT / "a2_w2_frontier"
SEAL_DIR = S2_ROOT / "s2_v4_final_seal"
W2A_DIR = S2_ROOT / "_cache/w2a_top60_factors"
W2B_DIR = S2_ROOT / "_cache/w2b_top60_factors"
NL_DIR = REFINERY / "nonlinear_u_shape_mine/nonlinear_bell_factors_pit"
AUDIT_DIR = REFINERY / "shared_audit_engine"

sys.path.insert(0, str(FRONTIER_DIR))
sys.path.insert(0, str(AUDIT_DIR))
from s2_frontier_env import PILLAR_SPECS, S2FrontierEnv, W2B_RAW, WARMUP_START, EVAL_START, cost_pair, rss_mb
from s2_frontier_engine import _eval_w6_and_ind, build_dual_rail_blend, summarize_window, summarize_full_blind
import pit_kill_switch_v4 as ks4


# 100% Neutralized V4 Pillar Specs (ZERO hardcoded is_tmt / is_ph / is_dv / 2024_plus_eps / static ptree!)
def _nl_file(prefix: str) -> Path:
    hits = sorted(NL_DIR.glob(f"{prefix}_*.npy"))
    assert len(hits) == 1, f"NL prefix {prefix} matched {hits}"
    return hits[0]


V4_LINEAR_PILLARS: dict[str, list[tuple[Path, float, str]]] = {
    # Original 7 clean W2A sub-pillars + cleaned neutral def_tech_neutral (no is_tmt!)
    "pm_fund": [(W2A_DIR / f"{fn}.npy", wt, "10y_full") for fn, wt in PILLAR_SPECS["pm_fund"]],
    "fwd_order": [(W2A_DIR / f"{fn}.npy", wt, "10y_full") for fn, wt in PILLAR_SPECS["fwd_order"]],
    "val_scis": [(W2A_DIR / f"{fn}.npy", wt, "10y_full") for fn, wt in PILLAR_SPECS["val_scis"]],
    "cap_ldr": [(W2A_DIR / f"{fn}.npy", wt, "10y_full") for fn, wt in PILLAR_SPECS["cap_ldr"]],
    "nf_anti": [(W2A_DIR / f"{fn}.npy", wt, "10y_full") for fn, wt in PILLAR_SPECS["nf_anti"]],
    "sw_br": [(W2A_DIR / f"{fn}.npy", wt, "10y_full") for fn, wt in PILLAR_SPECS["sw_br"]],
    "d7_cat": [(W2A_DIR / f"{fn}.npy", wt, "2021_plus_only") for fn, wt in PILLAR_SPECS["d7_cat"]],
    # Neutral replacement for old def_tech (removed d8_def_rotate_back_tech_core & d8_def_tmt_oversold_rebound_x_tmt)
    "def_tech": [
        (W2A_DIR / "d8_us_minus_sw2_60d.npy", 0.55, "10y_full"),
        (W2A_DIR / "d8_us_dist52_x_scis20.npy", 0.45, "10y_full"),
    ],
    # New L1: Clean Neutral W2B Cross-Source Pillars (2021+ only, 0.0 pre-2021)
    "w2b_heat_3l": [
        (W2B_DIR / "b1_sub_mainline120_x_vol_dry.npy", 0.30, "2021_plus_only"),
        (W2B_DIR / "b1_sw2_golden_x_3l_pull.npy", 0.25, "2021_plus_only"),
        (W2B_DIR / "b1_reg_fast_t1_x_sw2_pull.npy", 0.25, "2021_plus_only"),
        (W2B_DIR / "b1_dual_lmr_3l_blend.npy", 0.20, "2021_plus_only"),
    ],
    "w2b_ir_anti": [
        (W2B_DIR / "b3_cs_sweet_x_gb_warm_cont.npy", 0.25, "2021_plus_only"),
        (W2B_DIR / "b4_s2_comp_concept_auth.npy", 0.25, "2021_plus_only"),
        (W2B_DIR / "b4_auth_x_prevldr.npy", 0.20, "2021_plus_only"),
        (W2B_DIR / "b7_ov_02.npy", 0.20, "2021_plus_only"),
        (W2B_DIR / "b3_br_x_sw2_stealth_combo.npy", 0.10, "2021_plus_only"),
    ],
    # New L2: Neutral Nonlinear Inverted-U Bell Sweet-Zone Pillar (10y_full)
    "nl_bell_10y": [
        (_nl_file("nl08"), 0.25, "10y_full"),
        (_nl_file("nl09"), 0.25, "10y_full"),
        (_nl_file("nl05"), 0.20, "10y_full"),
        (_nl_file("nl26"), 0.15, "10y_full"),
        (_nl_file("nl29"), 0.15, "10y_full"),
    ],
}

# Step 1 IS-Discovered Nonlinear Multiplicative / Geometric Triples (streamed into float16!)
V4_SYNERGY_TRIPLES: dict[str, list[tuple[list[Path], float, str]]] = {
    # L1: 10y_full IS-top nonlinear pairs/triples (clean W2A)
    "syn_10y_rot": [
        ([W2A_DIR / "d3_nf_anti_trap_x_rev_acc.npy", W2A_DIR / "d5_capex_expand_combo.npy", W2A_DIR / "d5_dbl_inflect_score.npy"], 0.45, "10y_full"),
        ([W2A_DIR / "d2_cap_log_fmv.npy", W2A_DIR / "d5_fwd_order_x_margin_inf.npy", W2A_DIR / "d4_sa_bell_x_pe35.npy"], 0.35, "10y_full"),
        ([W2A_DIR / "d2_cap_log_fmv.npy", W2A_DIR / "d4_sa_add_x_cl_yoy.npy", W2A_DIR / "d5_peg_g3_vs_sw2.npy"], 0.20, "10y_full"),
    ],
    # L1: 2021+ W2B+W2A IS-top nonlinear triples (fast dip & oversold rebound)
    "syn_21_fast": [
        ([W2B_DIR / "b3_cs_sweet_x_gb_warm_cont.npy", W2B_DIR / "b7_ov_02.npy", W2B_DIR / "b1_sub_mainline120_x_vol_dry.npy"], 0.55, "2021_plus_only"),
        ([W2A_DIR / "d4_fh_hp_yoy_chg.npy", W2B_DIR / "b4_auth_x_dd60.npy", W2B_DIR / "b1_sub_mainline120_x_low_r20.npy"], 0.45, "2021_plus_only"),
    ],
    # L2: 10y_full Bell + Fundamental Geometric Triples (discovered in Step 1)
    "nl_tri_10y": [
        ([W2A_DIR / "d5_rev_vs_ps_scissor.npy", W2A_DIR / "d5_fwd_order_x_ocf.npy", _nl_file("nl08")], 0.55, "10y_full"),
        ([W2A_DIR / "d2_cap_log_fmv.npy", W2A_DIR / "d5_fwd_order_x_ocf.npy", _nl_file("nl09")], 0.45, "10y_full"),
    ],
}


def _rank01_row(mm: np.ndarray, t: int, m: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Strictly causal [0, 1] rank within sig_liq[t]; returns (cols_fin, u01) or None."""
    if not m.any():
        return None
    row = np.asarray(mm[t, m], dtype=np.float32)
    fin = np.isfinite(row)
    k = int(fin.sum())
    if k < 20:
        return None
    xv = row[fin].astype(np.float64)
    if xv.std() <= 1e-9:
        return None
    u = ((rankdata(xv, method="average") - 0.5) / float(k)).astype(np.float32)
    cols_fin = np.flatnonzero(m)[fin]
    return cols_fin, u


def build_v4_pillar_cache(out_dir: Path, cutoff_date: str | None = None) -> dict:
    """
    Precomputes 100% industry-neutral float16 cross-sectional pillars into `out_dir`.
    Reproduces exact 0.0 diff when truncated at `cutoff_date='2024-12-31'`.
    Peak RSS < 1.5 GB.
    """
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = S2FrontierEnv(cutoff_date=cutoff_date, load_w1a=False, load_pm=False, load_pillars=False)
    sig_liq = env.sig_liq
    T_ev, N = env.T, env.N
    t_max = min(T_ev, 2647)
    i21 = env.i21_ev
    dates_list = env.dates.tolist()

    del env.ao, env.ac_ff, env.fmv, env.pe, env.r5, env.r20, env.ab10, env.ab20, env.buy_ok, env.sell_ok, env.sw1, env.sw2, env.sw3, env
    gc.collect()

    all_pillar_names = list(V4_LINEAR_PILLARS.keys()) + list(V4_SYNERGY_TRIPLES.keys())

    # 1. Linear weighted centered-rank pillars [-0.5, +0.5]
    for p_name, items in V4_LINEAR_PILLARS.items():
        mm_out = np.lib.format.open_memmap(str(out_dir / f"{p_name}.npy"), mode="w+", dtype=np.float16, shape=(T_ev, N))
        mm_out[:] = np.float16(0.0)
        acc = np.zeros((T_ev, N), dtype=np.float32)

        for fp, wt, scope in items:
            if not fp.exists():
                continue
            mm = np.load(fp, mmap_mode="r")
            t_lo = i21 if scope != "10y_full" else 0
            for t in range(t_lo, t_max):
                res = _rank01_row(mm, t, sig_liq[t])
                if res is None:
                    continue
                cols_fin, u = res
                acc[t, cols_fin] += np.float32(wt) * (u - np.float32(0.5))
            del mm
            gc.collect()
        # Normalize per-date by active weight sum so 2021+ / 10y_full keep consistent scale
        for t in range(t_max):
            tot_wt = sum(wt for fp, wt, sc in items if fp.exists() and (sc == "10y_full" or t >= i21))
            if tot_wt > 0:
                acc[t] /= np.float32(tot_wt)
        mm_out[:] = acc.astype(np.float16)
        mm_out.flush()
        del acc, mm_out
        gc.collect()

    # 2. Nonlinear Geometric Triple Synergy pillars (cbrt(uA * uB * uC) - 0.5)
    for p_name, items in V4_SYNERGY_TRIPLES.items():
        mm_out = np.lib.format.open_memmap(str(out_dir / f"{p_name}.npy"), mode="w+", dtype=np.float16, shape=(T_ev, N))
        mm_out[:] = np.float16(0.0)
        acc = np.zeros((T_ev, N), dtype=np.float32)
        for paths, wt, scope in items:
            mms = [np.load(p, mmap_mode="r") for p in paths]
            t_lo = i21 if scope != "10y_full" else 0
            for t in range(t_lo, t_max):
                m = sig_liq[t]
                if not m.any():
                    continue
                cols_m = np.flatnonzero(m)
                prod = np.ones(len(cols_m), dtype=np.float32)
                ok_all = np.ones(len(cols_m), dtype=bool)
                for mm in mms:
                    v = np.asarray(mm[t, cols_m], dtype=np.float32)
                    fin = np.isfinite(v)
                    k = int(fin.sum())
                    if k < 20 or np.std(v[fin]) <= 1e-9:
                        ok_all[:] = False
                        break
                    u = np.zeros(len(cols_m), dtype=np.float32)
                    u[fin] = ((rankdata(v[fin], method="average") - 0.5) / float(k)).astype(np.float32)
                    ok_all &= fin
                    prod *= u
                if ok_all.sum() >= 20:
                    cols_ok = cols_m[ok_all]
                    g3 = np.cbrt(np.maximum(prod[ok_all], 0.0)) - np.float32(0.5)
                    acc[t, cols_ok] += np.float32(wt) * g3
            for mm in mms:
                del mm
            gc.collect()
        for t in range(t_max):
            tot_wt = sum(wt for _, wt, sc in items if sc == "10y_full" or t >= i21)
            if tot_wt > 0:
                acc[t] /= np.float32(tot_wt)
        mm_out[:] = acc.astype(np.float16)
        mm_out.flush()
        del acc, mm_out
        gc.collect()

    meta = {
        "cutoff_date": cutoff_date or str(dates_list[-1]),
        "T_ev": int(T_ev),
        "N": int(N),
        "dates": dates_list,
        "pillars": all_pillar_names,
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[V4PillarCache] cutoff={cutoff_date or 'FULL'} T={T_ev} pillars={len(all_pillar_names)} RSS={meta['peak_rss_mb']} MB ({meta['elapsed_sec']}s)", flush=True)
    return meta


def attach_ma30_and_r60(env: S2FrontierEnv, cutoff_date: str | None = None) -> None:
    """Lazily builds strictly causal `ab30` (T_ev, N bool) and `r60` (T_ev, N float16) via chunked mmap (<35 MB)."""
    if hasattr(env, "ab30") and hasattr(env, "r60"):
        return
    dates_full = np.array([str(d) for d in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    i_w = int(np.searchsorted(dates_full, WARMUP_START, side="left"))
    t_end = int(np.searchsorted(dates_full, cutoff_date, side="right")) if cutoff_date else len(dates_full)
    dates_w = dates_full[i_w:t_end]
    T_ev, N = env.T, env.N
    i16_w = int(np.searchsorted(dates_w, EVAL_START, side="left"))
    pre_rows = i16_w  # rows from 2015-01-05 .. 2015-12-31

    mm_ht = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    mm_ac = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")

    ab30 = np.zeros((T_ev, N), dtype=bool)
    r60 = np.full((T_ev, N), np.nan, dtype=np.float16)
    chunk = 400
    for c0 in range(0, N, chunk):
        c1 = min(N, c0 + chunk)
        ac_pre = np.where(mm_ht[i_w : i_w + pre_rows, c0:c1], mm_ac[i_w : i_w + pre_rows, c0:c1], np.nan)
        ac_pre = pd.DataFrame(ac_pre).ffill().to_numpy(np.float32)
        ac_all = np.vstack([ac_pre, env.ac_ff[:, c0:c1]])
        m30 = pd.DataFrame(ac_all).rolling(30, min_periods=20).mean().to_numpy(np.float32)[pre_rows:]
        ab30[:, c0:c1] = np.isfinite(env.ac_ff[:, c0:c1]) & np.isfinite(m30) & (env.ac_ff[:, c0:c1] > m30)
        pk = ac_all[pre_rows - 60 : pre_rows + T_ev - 60]
        with np.errstate(divide="ignore", invalid="ignore"):
            r60_c = np.where((pk > 0) & np.isfinite(env.ac_ff[:, c0:c1]), env.ac_ff[:, c0:c1] / pk - 1.0, np.nan)
        r60[:, c0:c1] = r60_c.astype(np.float16)
        del ac_pre, ac_all, m30, r60_c
    del mm_ht, mm_ac
    gc.collect()
    env.ab30 = ab30
    env.r60 = r60


class FastKillSwitchCache:
    """Fast memoized causal lookup wrapper around `pit_kill_switch_v4.KillSwitchEngine`."""

    def __init__(self, ks_eng: ks4.KillSwitchEngine | None, mode: str = "full_pit"):
        self.eng = ks_eng
        self.mode = mode
        self._ks_cache: dict[tuple[str, str], bool] = {}
        self._apr_cache: dict[tuple[str, str], bool] = {}

    def is_hard_kill(self, td: str, code6: str) -> bool:
        if self.eng is None:
            return False
        k = (td, code6)
        v = self._ks_cache.get(k)
        if v is not None:
            return v
        df = self.eng.evaluate_pairs([td], [code6], mode=self.mode)
        v = bool(df["hard_kill"].iloc[0])
        self._ks_cache[k] = v
        return v

    def is_april_pure_story_trap(self, td: str, code6: str) -> bool:
        """Wave 9 S1 April Guillotine rule: psTTM >= 12 OR dnp_yoy_q < 0 OR ocf_to_ni_ttm < 0.30 OR ea_neg_20d == 1."""
        if self.eng is None:
            return False
        k = (td, code6)
        v = self._apr_cache.get(k)
        if v is not None:
            return v
        T = len(self.eng.cal_dates)
        pos_t = int(np.searchsorted(self.eng.cal_dates, td, side="right")) - 1
        tid = min(max(pos_t, 0), T - 1) if T > 0 else -1
        td_ord = ks4._to_ord(td)
        sw1, _ = self.eng.get_sw(code6, td)
        dctx = self.eng._get_daily_ctx(code6, tid)
        _, _, _, _, idx_st, snap = self.eng._eval_fundamental_rules(code6, td, td_ord, sw1, dctx)
        ps = dctx["ps"]
        dnp_q = snap.get("dnp_yoy", np.nan)
        ocf_ni = snap.get("ocf_ni", np.nan)
        ea_neg = snap.get("ea_neg_20d", 0.0) >= 1.0
        trap = (
            (np.isfinite(ps) and ps >= 12.0)
            or (np.isfinite(dnp_q) and dnp_q < 0.0)
            or (np.isfinite(ocf_ni) and ocf_ni < 0.30)
            or ea_neg
        )
        self._apr_cache[k] = bool(trap)
        return bool(trap)


def _score_v4_candidates(
    env: S2FrontierEnv,
    t_sig: int,
    t_cur: int,
    mode: str,
    cands: np.ndarray,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal V4 stock + sector ranking supporting L0..L4 features cleanly."""
    if len(cands) == 0 or t_sig >= 2647:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)

    d_sig_s = str(env.dates[t_sig])
    mmdd = d_sig_s[5:10]
    in_apr = bool(cfg.get("use_apr_guillotine", False)) and ("03-25" <= mmdd <= "04-30")
    in_oct = bool(cfg.get("use_oct_switch", False)) and ("10-10" <= mmdd <= "11-10")

    sw2_des20 = np.nan_to_num(env.w1a_sw2["desoe_strength_20d"][t_sig], nan=0.0)
    sw2_pma20 = np.nan_to_num(env.w1a_sw2["pct_above_ma20"][t_sig], nan=0.5)
    sw2_pmac5 = np.nan_to_num(env.w1a_sw2["pct_above_ma20_chg5d"][t_sig], nan=0.0)
    sw2_fl120 = np.nan_to_num(env.w1a_sw2["flash_share_120d"][t_sig], nan=0.0)
    sw2_ovsh = np.nan_to_num(env.w1a_sw2["overnight_share"][t_sig], nan=0.0)
    sw2_brfc = np.nan_to_num(env.w1a_sw2["broker_first_cov_share"][t_sig], nan=0.0)
    sw2_l3 = np.nan_to_num(env.w1a_sw2["inst_lead_minus_retail_lag_3layer"][t_sig], nan=0.0)
    sw2_gold = np.nan_to_num(env.w1a_sw2["early_inst_golden_flag"][t_sig], nan=0.0)
    sw2_rlag = np.nan_to_num(env.w1a_sw2["retail_lag_pct_rank"][t_sig], nan=0.5)
    sw2_p95 = np.nan_to_num(env.w1a_sw2["ind_rep_crowding_p95_flag"][t_sig], nan=0.0)
    sw2_esc = np.nan_to_num(env.w1a_sw2["ind_rep_crowding_escape_alarm"][t_sig], nan=0.0)
    sw2_sr20 = np.nan_to_num(env.w1a_sw2["ex_top3_ew_ret_20d"][t_sig], nan=0.0)
    sw2_n2y = np.nan_to_num(env.w1a_sw2["n_stocks_amt20_ge2y"][t_sig], nan=0.0)

    sw2_elig = (sw2_n2y >= 3) & (sw2_esc < 1.0) & (~((sw2_p95 >= 1.0) & (sw2_rlag >= 0.70))) & (sw2_rlag < 0.88)

    s2_ids = env.sw2[t_sig, cands]
    s3_ids = env.sw3[t_sig, cands]
    k2 = sw2_des20.shape[0]
    k3 = env.w1a_sw3["desoe_strength_20d"].shape[1]
    s2c = np.clip(s2_ids, 0, k2 - 1)
    s3c = np.clip(s3_ids, 0, k3 - 1)
    has_s2 = (s2_ids >= 0) & (s2_ids != env.sv["unk2"])
    has_s3 = (s3_ids >= 0) & (s3_ids != env.sv["unk3"])

    des2 = np.where(has_s2, sw2_des20[s2c], 0.0)
    des3 = np.where(has_s3, np.nan_to_num(env.w1a_sw3["desoe_strength_20d"][t_sig, s3c], nan=0.0), 0.0)
    sr20 = np.where(has_s2, sw2_sr20[s2c], 0.0)
    pma20 = np.where(has_s2, sw2_pma20[s2c], 0.5)
    pma_c5 = np.where(has_s2, sw2_pmac5[s2c], 0.0)
    n2y = np.where(has_s2, sw2_n2y[s2c], 0.0)
    fl120 = np.where(has_s2, sw2_fl120[s2c], 0.0)
    ovsh = np.where(has_s2, sw2_ovsh[s2c], 0.0)
    brfc = np.where(has_s2, sw2_brfc[s2c], 0.0)
    l3 = np.where(has_s2, sw2_l3[s2c], 0.0)
    gold = np.where(has_s2, sw2_gold[s2c], 0.0)
    rlag = np.where(has_s2, sw2_rlag[s2c], 0.5)
    p95 = np.where(has_s2, sw2_p95[s2c], 0.0)
    esc = np.where(has_s2, sw2_esc[s2c], 0.0)

    # Stock open gap (board-differentiated if Wave 10 L4a enabled!)
    ao_c = env.ao[t_cur, cands]
    ac_prev = env.ac_ff[t_sig, cands]
    gap = np.where((ac_prev > 0) & np.isfinite(ao_c), ao_c / ac_prev - 1.0, 999.0)
    if cfg.get("use_board_sweet_gap", False):
        is_20 = env.is_kcb[cands] | (env.is_cyb[cands] & (t_cur >= env.i20_ev))
        g10_lo = float(cfg.get("gap10_lo", -0.025))
        g10_hi = float(cfg.get("gap10_hi", 0.030))
        g20_lo = float(cfg.get("gap20_lo", -0.025))
        g20_hi = float(cfg.get("gap20_hi", 0.045))
        g_lo_arr = np.where(is_20, g20_lo, g10_lo)
        g_hi_arr = np.where(is_20, g20_hi, g10_hi)
        gap_ok = (gap >= g_lo_arr) & (gap <= g_hi_arr)
    else:
        gap_lo = float(cfg.get("gap_lo", -0.035))
        gap_hi = float(cfg.get("gap_hi", 0.050))
        gap_ok = (gap >= gap_lo) & (gap <= gap_hi)

    pe_v = env.pe[t_sig, cands]
    r5_v = np.nan_to_num(env.r5[t_sig, cands], nan=0.0)
    r20_v = np.nan_to_num(env.r20[t_sig, cands], nan=0.0)
    r60_v = np.nan_to_num(np.asarray(env.r60[t_sig, cands], np.float64), nan=0.0) if hasattr(env, "r60") else np.zeros(len(cands))
    ab20_v = env.ab20[t_sig, cands]
    ab10_v = env.ab10[t_sig, cands]
    no_overheat = (esc < 1.0) & (~((p95 >= 1.0) & (rlag >= 0.70))) & (rlag < 0.88)

    # Pull neutral pillars
    def _pil(nm: str) -> np.ndarray:
        if nm in env.pillars:
            return np.asarray(env.pillars[nm][t_sig, cands], np.float64)
        return np.zeros(len(cands), dtype=np.float64)

    p_pm = _pil("pm_fund")
    p_ord = _pil("fwd_order")
    p_val = _pil("val_scis")
    p_cap = _pil("cap_ldr")
    p_nf = _pil("nf_anti")
    p_def = _pil("def_tech")
    p_d7 = _pil("d7_cat") if t_sig >= env.i21_ev else np.zeros(len(cands))
    p_w2b_h = _pil("w2b_heat_3l") if t_sig >= env.i21_ev else np.zeros(len(cands))
    p_w2b_ir = _pil("w2b_ir_anti") if t_sig >= env.i21_ev else np.zeros(len(cands))
    p_syn10 = _pil("syn_10y_rot")
    p_syn21 = _pil("syn_21_fast") if t_sig >= env.i21_ev else np.zeros(len(cands))
    p_nl = _pil("nl_bell_10y")
    p_nl_tri = _pil("nl_tri_10y")
    pm_new = ((env.pm_new_entry[t_sig, cands] > 0) | (env.pm_heavy_add[t_sig, cands] > 0)).astype(np.float64)

    sec_sc = (
        0.35 * np.clip(des2 * 3.0, -0.5, 1.5)
        + 0.20 * np.clip(des3 * 3.0, -0.5, 1.5)
        + 0.15 * np.clip(pma_c5 * 4.0, -0.3, 0.8)
        + 0.25 * np.clip(l3, -0.5, 1.5)
        + 0.20 * gold
        + 0.15 * np.clip(brfc * 5.0, 0.0, 1.0)
        + 0.15 * np.clip(fl120 * 40.0, 0.0, 1.0)
        + 0.10 * np.clip(ovsh * 2.0, 0.0, 0.8)
    )

    if mode == "MODE_1_UNIPOLAR":
        mc = cfg.get("m1", {})
        pe_max = float(mc.get("pe_max", 90.0))
        r20_max = float(mc.get("r20_max", 0.18))
        r5_max = float(mc.get("r5_max", 0.06))
        pma_min = float(mc.get("pma_min", 0.40))
        sc_min = float(mc.get("score_min", 0.35))
        sec_ok = (n2y >= 3) & no_overheat & (sr20 >= -0.05) & (sr20 <= 0.22) & (pma20 >= pma_min)
        stk_ok = gap_ok & (pe_v > 0) & (pe_v < pe_max) & ab20_v & (r5_v <= r5_max) & (r20_v <= r20_max)
        if in_oct:
            oct_r60_max = float(cfg.get("oct_r60_max", 0.25))
            stk_ok = stk_ok & (r60_v <= oct_r60_max)
        mask = sec_ok & stk_ok
        w_val_eff = float(mc.get("w_val", 0.40)) * (1.5 if (in_oct or in_apr) else 1.0)
        sc = (
            float(mc.get("w_pm", 1.15)) * p_pm
            + float(mc.get("w_ord", 1.00)) * p_ord
            + float(mc.get("w_cap", 0.55)) * p_cap
            + w_val_eff * p_val
            + float(mc.get("w_nf", 0.30)) * p_nf
            + float(mc.get("w_d7", 0.65)) * p_d7
            + 0.20 * pm_new
            + float(mc.get("w_sec", 0.45)) * sec_sc
            + float(mc.get("w_w2b_h", 0.0)) * p_w2b_h
            + float(mc.get("w_w2b_ir", 0.0)) * p_w2b_ir
            + float(mc.get("w_syn10", 0.0)) * p_syn10
            + float(mc.get("w_nl", 0.0)) * p_nl
            + float(mc.get("w_nl_tri", 0.0)) * p_nl_tri
        )

    elif mode == "MODE_2A_BULL":
        mc = cfg.get("m2a", {})
        pe_max = float(mc.get("pe_max", 80.0))
        r20_max = float(mc.get("r20_max", 0.16))
        r5_max = float(mc.get("r5_max", 0.05))
        sc_min = float(mc.get("score_min", 1.25))
        sec_ok = (n2y >= 3) & no_overheat & (sr20 >= -0.05) & (sr20 <= 0.20) & (pma20 >= 0.38)
        stk_ok = gap_ok & (pe_v > 0) & (pe_v < pe_max) & ab20_v & (r5_v <= r5_max) & (r20_v <= r20_max)
        if in_oct:
            oct_r60_max = float(cfg.get("oct_r60_max", 0.25))
            stk_ok = stk_ok & (r60_v <= oct_r60_max)
        mask = sec_ok & stk_ok
        w_val_eff = float(mc.get("w_val", 0.55)) * (1.5 if (in_oct or in_apr) else 1.0)
        sc = (
            float(mc.get("w_pm", 1.10)) * p_pm
            + float(mc.get("w_ord", 0.90)) * p_ord
            + float(mc.get("w_cap", 0.60)) * p_cap
            + w_val_eff * p_val
            + float(mc.get("w_nf", 0.35)) * p_nf
            + float(mc.get("w_d7", 0.60)) * p_d7
            + 0.18 * pm_new
            + float(mc.get("w_sec", 0.40)) * sec_sc
            + float(mc.get("w_w2b_h", 0.0)) * p_w2b_h
            + float(mc.get("w_w2b_ir", 0.0)) * p_w2b_ir
            + float(mc.get("w_syn10", 0.0)) * p_syn10
            + float(mc.get("w_syn21", 0.0)) * p_syn21
            + float(mc.get("w_nl", 0.0)) * p_nl
            + float(mc.get("w_nl_tri", 0.0)) * p_nl_tri
        )

    elif mode == "MODE_2B_CHOP":
        mc = cfg.get("m2b", {})
        pe_max = float(mc.get("pe_max", 70.0))
        r20_max = float(mc.get("r20_max", 0.10))
        r5_max = float(mc.get("r5_max", 0.04))
        sc_min = float(mc.get("score_min", 1.10))
        sec_ok = (n2y >= 3) & no_overheat & (sr20 <= 0.12)
        stk_ok = gap_ok & (pe_v > 0) & (pe_v < pe_max) & (r5_v <= r5_max) & (r20_v <= r20_max)
        mask = sec_ok & stk_ok
        sc = (
            0.70 * p_pm + 0.85 * p_ord + 0.80 * p_val + 0.70 * p_nf + 0.75 * p_d7 + 0.15 * pm_new
            + 0.35 * sec_sc + float(mc.get("w_syn21", 0.75)) * p_syn21 + float(mc.get("w_nl_tri", 0.50)) * p_nl_tri
        )

    elif mode in ("MODE_3_PHARMA", "MODE_3_CONS", "MODE_3_DIV"):
        mc = cfg.get("m3", {})
        sc_min = float(mc.get("score_min", 0.70))
        if mode == "MODE_3_PHARMA":
            sec_m = (env.sw1[t_sig, cands] == env.m1["医药生物"])
        elif mode == "MODE_3_CONS":
            sec_m = np.isin(env.sw1[t_sig, cands], [env.m1["食品饮料"], env.m1["家用电器"]])
        else:
            sec_m = np.isin(env.sw1[t_sig, cands], [env.m1["银行"], env.m1["煤炭"], env.m1["公用事业"], env.m1["石油石化"]])
        stk_ok = gap_ok & sec_m & (pe_v > 0) & (pe_v < 85.0) & (r5_v <= 0.045)
        mask = stk_ok
        sc = (
            1.00 * p_pm + 0.90 * p_ord + 0.80 * _pil("sw_br") + 0.65 * p_cap + 0.40 * p_val + 0.15 * pm_new
            + float(mc.get("w_syn10", 0.0)) * p_syn10 + float(mc.get("w_nl", 0.0)) * p_nl
        )

    elif mode == "MODE_TMT_OVERSOLD":
        mc = cfg.get("mtmt", {})
        sc_min = float(mc.get("score_min", 0.85))
        tmt_ids = [env.m1["电子"], env.m1["通信"], env.m1["计算机"], env.m1["传媒"]]
        sec_m = np.isin(env.sw1[t_sig, cands], tmt_ids)
        stk_ok = gap_ok & sec_m & no_overheat & (pe_v > 0) & (pe_v < 120.0) & (r5_v <= 0.05) & (r20_v <= 0.05)
        if mc.get("req_ab10", False):
            stk_ok = stk_ok & ab10_v
        mask = stk_ok
        sc = (
            0.95 * p_def + 0.90 * p_val + 0.85 * p_ord + 0.70 * p_nf + 0.55 * p_pm + 0.60 * p_d7
            + 0.40 * sec_sc + float(mc.get("w_syn21", 0.70)) * p_syn21 + float(mc.get("w_w2b_ir", 0.50)) * p_w2b_ir
        )
    else:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)

    mask = mask & (sc >= sc_min)
    idx_ok = np.flatnonzero(mask)
    if len(idx_ok) == 0:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
    sel_j = cands[idx_ok]
    sel_sc = sc[idx_ok]

    # Scale-invariant optional tie-break / rerank strictly AFTER L0 eligibility threshold (`sc >= sc_min`)
    rr = cfg.get("rerank")
    if rr and len(sel_j) > 1:
        def _pil_j(nm: str) -> np.ndarray:
            if nm in env.pillars:
                return np.asarray(env.pillars[nm][t_sig, sel_j], np.float64)
            return np.zeros(len(sel_j), dtype=np.float64)

        adj = (
            float(rr.get("w2b_h", 0.0)) * (_pil_j("w2b_heat_3l") if t_sig >= env.i21_ev else 0.0)
            + float(rr.get("w2b_ir", 0.0)) * (_pil_j("w2b_ir_anti") if t_sig >= env.i21_ev else 0.0)
            + float(rr.get("syn10", 0.0)) * _pil_j("syn_10y_rot")
            + float(rr.get("syn21", 0.0)) * (_pil_j("syn_21_fast") if t_sig >= env.i21_ev else 0.0)
            + float(rr.get("nl", 0.0)) * _pil_j("nl_bell_10y")
            + float(rr.get("nl_tri", 0.0)) * _pil_j("nl_tri_10y")
        )
        sel_sc = sel_sc + adj

    ord_i = np.argsort(-sel_sc, kind="mergesort")
    return sel_j[ord_i].astype(np.int32), sel_sc[ord_i].astype(np.float64)


def simulate_s2_v4(
    env: S2FrontierEnv,
    cfg: dict,
    buy_cost: float = 0.00125,
    sell_cost: float = 0.00175,
    ks_cache: FastKillSwitchCache | None = None,
    max_t: int | None = None,
) -> dict:
    """
    Causal open-executable Strategy 2 V4 portfolio simulator supporting L0..L5 ablation & strict `max_t` truncation.
    """
    use_w6 = bool(cfg.get("use_w6", True))
    use_ind_exit = bool(cfg.get("use_ind_exit", True))
    use_ks = bool(cfg.get("use_kill_switch", False)) and (ks_cache is not None)
    use_apr_g = bool(cfg.get("use_apr_guillotine", False)) and (ks_cache is not None)
    use_ma30_guard = bool(cfg.get("use_ma30_guard", False)) and hasattr(env, "ab30")
    use_swap_barrier = bool(cfg.get("use_swap_barrier", False))

    T = min(env.T, int(max_t)) if max_t is not None else env.T
    dates = env.dates
    sw2_names = env.sv["sw2"]
    states = env.states
    s3_sub = env.s3_sub
    tmt_ov = env.tmt_ov_gate
    tmt_r20 = env.tmt_ret20_t1

    slots_cfg = cfg.get("slots", {})
    exits_cfg = cfg.get("exits", {})
    enable_m2a = bool(cfg.get("enable_m2a", True))
    enable_m2b = bool(cfg.get("enable_m2b", False))
    enable_m3 = bool(cfg.get("enable_m3", False))
    enable_mtmt = bool(cfg.get("enable_mtmt", False))
    mtmt_in_bear = bool(cfg.get("mtmt_in_bear", True))
    mtmt_stab_r5 = float(cfg.get("mtmt_stab_r5", -0.02))
    bear_cut_weak = bool(cfg.get("bear_cut_weak", False))

    positions: list[dict] = []
    trades: list[dict] = []
    cooldown_until: dict[int, int] = {}
    last_entry_by_mode: dict[str, int] = {}
    ks_killed_cnt = 0
    apr_killed_cnt = 0

    daily_nav = np.ones(T, dtype=np.float64)
    nav_cur = 1.0

    for t in range(T):
        d_cur = str(dates[t])
        daily_pnl = 0.0

        # 1. Process scheduled open exits
        if t > 0:
            still = []
            for p in positions:
                j = p["j"]
                li = int(env.last_idx[j])
                if p["pending_exit"]:
                    can_sell = bool(env.sell_ok[t, j])
                    is_delist = (li >= 0 and t >= li)
                    if can_sell or is_delist:
                        if can_sell and np.isfinite(env.ao[t, j]) and env.ao[t, j] > 0:
                            px_x = float(env.ao[t, j])
                            rsn_fin = p["exit_reason"]
                        else:
                            px_x = float(env.ac_ff[min(t, max(0, li)), j])
                            rsn_fin = "DELIST_END"
                        px_net = px_x * (1.0 - sell_cost)
                        r_d = px_net / max(p["prev_val"], 1e-12) - 1.0
                        daily_pnl += p["alloc_frac"] * r_d
                        ret_tot = px_net / p["entry_px"] - 1.0
                        trades.append({
                            "config_id": cfg.get("config_id", "S2_V4"),
                            "signal_date": str(dates[p["signal_t"]]),
                            "entry_date": str(dates[p["entry_t"]]),
                            "exit_date": d_cur,
                            "ticker": str(env.tickers[j]),
                            "name": str(env.tickers[j]),
                            "sw2": p["sw2_name"],
                            "state": p["entry_state"],
                            "mode": p["mode"],
                            "hold_days": t - p["entry_t"],
                            "reason": rsn_fin,
                            "alloc_frac": round(p["alloc_frac"], 6),
                            "ret": round(float(ret_tot), 6),
                            "score": round(p["score"], 4),
                            "dt_defer_days": int(p["dt_defer_days"]),
                        })
                        cooldown_until[j] = t + (2 if rsn_fin.startswith(("Fixed", "ASYM_BASE", "RATCHET")) else 4)
                    else:
                        p["dt_defer_days"] += 1
                        px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
                        r_d = px_c / max(p["prev_val"], 1e-12) - 1.0
                        daily_pnl += p["alloc_frac"] * r_d
                        p["prev_val"] = px_c
                        still.append(p)
                else:
                    still.append(p)
            positions = still

        # 2. Final EOD_OPEN close
        if t == T - 1:
            for p in positions:
                j = p["j"]
                px_c = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
                px_net = px_c * (1.0 - sell_cost)
                r_d = px_net / max(p["prev_val"], 1e-12) - 1.0
                daily_pnl += p["alloc_frac"] * r_d
                ret_tot = px_net / p["entry_px"] - 1.0
                trades.append({
                    "config_id": cfg.get("config_id", "S2_V4"),
                    "signal_date": str(dates[p["signal_t"]]),
                    "entry_date": str(dates[p["entry_t"]]),
                    "exit_date": d_cur,
                    "ticker": str(env.tickers[j]),
                    "name": str(env.tickers[j]),
                    "sw2": p["sw2_name"],
                    "state": p["entry_state"],
                    "mode": p["mode"],
                    "hold_days": t - p["entry_t"] + 1,
                    "reason": "EOD_OPEN",
                    "alloc_frac": round(p["alloc_frac"], 6),
                    "ret": round(float(ret_tot), 6),
                    "score": round(p["score"], 4),
                    "dt_defer_days": int(p["dt_defer_days"]),
                })
            nav_cur *= (1.0 + daily_pnl)
            daily_nav[t] = nav_cur
            break

        # 3. Entry selection (strictly t_sig = t-1!)
        if t > 0:
            t_sig = t - 1
            d_sig_s = str(dates[t_sig])
            mmdd_sig = d_sig_s[5:10]
            in_apr_sig = use_apr_g and ("03-25" <= mmdd_sig <= "04-30")
            st = str(states[t])
            bull_broad = (env.csi300_ab60_t1[t] == 1.0) or (env.all_a_ab60_t1[t] >= 0.48)
            is_ov = (tmt_ov[t] == 1) and (tmt_r20[t] >= -0.35) and (float(env.reg_df["tmt_ret5_t1"].iloc[t] or 0.0) >= mtmt_stab_r5)

            eff_mode = "CASH"
            if st == "STATE_1_UNIPOLAR_MAINLINE":
                eff_mode = "MODE_1_UNIPOLAR"
            elif st == "STATE_3_TECH_EARLY_BREAK_DEFENSE":
                if enable_m3:
                    subm = str(s3_sub[t])
                    eff_mode = "MODE_3_CONS" if subm == "CONS_OVERRIDE" else ("MODE_3_DIV" if subm == "DIV_FLOOR" else "MODE_3_PHARMA")
            elif st == "STATE_2_FAST_ROTATION":
                if enable_mtmt and is_ov and (not bull_broad):
                    eff_mode = "MODE_TMT_OVERSOLD"
                elif bull_broad and enable_m2a:
                    eff_mode = "MODE_2A_BULL"
                elif enable_m2b:
                    eff_mode = "MODE_2B_CHOP"
            elif st == "STATE_4_BEAR_FREEZE_CASH":
                if enable_mtmt and mtmt_in_bear and is_ov:
                    eff_mode = "MODE_TMT_OVERSOLD"

            if eff_mode != "CASH":
                sl_spec = slots_cfg.get(eff_mode, {"max_s": 2, "w_slot": 0.50, "cad": 5, "max_per_day": 1, "max_per_sw2": 1})
                max_s = int(sl_spec["max_s"])
                w_slot = float(sl_spec["w_slot"])
                cad = int(sl_spec.get("cad", 5))
                max_per_day = int(sl_spec.get("max_per_day", 1))
                max_per_sw2 = int(sl_spec.get("max_per_sw2", 1))

                used_alloc = sum(p["alloc_frac"] for p in positions)
                mode_occ = sum(1 for p in positions if p["mode"] == eff_mode)
                free_alloc = max(0.0, 1.0 - used_alloc)
                last_e = last_entry_by_mode.get(eff_mode, -999)

                if mode_occ < max_s and free_alloc >= min(w_slot, 0.15) - 1e-6 and (t - last_e >= cad):
                    cands = np.flatnonzero(env.sig_liq[t_sig] & env.buy_ok[t])
                    held_j = {p["j"] for p in positions}
                    if len(held_j):
                        cands = cands[~np.isin(cands, list(held_j))]
                    if len(cands) > 0:
                        cands = np.array([c for c in cands if cooldown_until.get(int(c), -1) <= t], dtype=np.int32)

                    sel_j, sel_sc = _score_v4_candidates(env, t_sig, t, eff_mode, cands, cfg)
                    if len(sel_j) > 0:
                        sw2_cnt: dict[int, int] = {}
                        for p in positions:
                            sw2_cnt[p["sw2_id"]] = sw2_cnt.get(p["sw2_id"], 0) + 1
                        need = min(max_s - mode_occ, max_per_day)
                        entered = 0
                        for cj, sc_val in zip(sel_j, sel_sc):
                            cj = int(cj)
                            sid = int(env.sw2[t_sig, cj])
                            if max_per_sw2 > 0 and sw2_cnt.get(sid, 0) >= max_per_sw2:
                                continue
                            af = min(w_slot, free_alloc)
                            if af < 0.10:
                                break
                            c6 = str(env.codes[cj])
                            # L3: Wave 9 April Guillotine (pure-story cash/earnings veto strictly 03-25..04-30)
                            if in_apr_sig and ks_cache.is_april_pure_story_trap(d_sig_s, c6):
                                apr_killed_cnt += 1
                                continue
                            # L5: Wave 9/V4 shared pit_kill_switch_v4 12-rule HARD_KILL gate
                            if use_ks and ks_cache.is_hard_kill(d_sig_s, c6):
                                ks_killed_cnt += 1
                                continue

                            ao_e = float(env.ao[t, cj])
                            if not np.isfinite(ao_e) or ao_e <= 0:
                                continue
                            entry_px = ao_e * (1.0 + buy_cost)
                            positions.append({
                                "j": cj, "signal_t": t_sig, "entry_t": t,
                                "entry_px": entry_px, "prev_val": entry_px,
                                "peak_c": float(env.ac_ff[t, cj]) if np.isfinite(env.ac_ff[t, cj]) else ao_e,
                                "peak_ret": 0.0, "below_ma_streak": 0, "promoted": False,
                                "pending_exit": False, "exit_reason": "", "alloc_frac": af,
                                "entry_state": st, "mode": eff_mode, "sw2_id": sid,
                                "sw2_name": str(sw2_names[sid]) if sid < len(sw2_names) else "未知",
                                "score": float(sc_val), "dt_defer_days": 0,
                            })
                            free_alloc -= af
                            sw2_cnt[sid] = sw2_cnt.get(sid, 0) + 1
                            entered += 1
                            if entered >= need or free_alloc < 0.10:
                                break
                        if entered > 0:
                            last_entry_by_mode[eff_mode] = t

            # L4c: Wave 10 Anti-Churning Swap Check (only if slot full by >=10d stalled <10% holding & +30pt advantage)
            if use_swap_barrier and len(positions) > 0 and eff_mode in ("MODE_1_UNIPOLAR", "MODE_2A_BULL"):
                # Never touch any winner >= +25% (`locked_no_voluntary_swap`); only consider >=10d dead holdings with ret in [-5%, +10%]
                cands_sw = np.flatnonzero(env.sig_liq[t_sig] & env.buy_ok[t])
                if len(cands_sw) > 0:
                    held_j = {p["j"] for p in positions}
                    cands_sw = cands_sw[~np.isin(cands_sw, list(held_j))]
                    sel_sw, sc_sw = _score_v4_candidates(env, t_sig, t, eff_mode, cands_sw, cfg)
                    if len(sel_sw) > 0:
                        top_sc = float(sc_sw[0])
                        # Score advantage >= 0.45 (~30+ percentile pts in rank-sum space)
                        min_adv = float(cfg.get("swap_score_adv", 0.50))
                        for p in positions:
                            if p["pending_exit"] or p["mode"] != eff_mode:
                                continue
                            h_cur = t - p["entry_t"]
                            r_cur = float(env.ac_ff[t_sig, p["j"]]) / p["entry_px"] - 1.0
                            if h_cur >= 10 and (-0.08 <= r_cur <= 0.10) and (top_sc - p["score"] >= min_adv):
                                # Check if holding is healthy (>MA20) or stalled (<MA20 / weak)
                                if not env.ab20[t_sig, p["j"]]:
                                    p["pending_exit"] = True
                                    p["exit_reason"] = "W10_SMART_SWAP"
                                    break

        # 4. Daily MTM update
        for p in positions:
            j = p["j"]
            c_t = float(env.ac_ff[t, j]) if np.isfinite(env.ac_ff[t, j]) else p["prev_val"]
            r_d = c_t / max(p["prev_val"], 1e-12) - 1.0
            daily_pnl += p["alloc_frac"] * r_d
            p["prev_val"] = c_t
            if c_t > p["peak_c"]:
                p["peak_c"] = c_t
            cur_ret = c_t / p["entry_px"] - 1.0
            if cur_ret > p["peak_ret"]:
                p["peak_ret"] = cur_ret

        nav_cur *= (1.0 + daily_pnl)
        daily_nav[t] = nav_cur

        # 5. EOD Exit Evaluation
        for p in positions:
            if p["pending_exit"]:
                continue
            j = p["j"]
            li = int(env.last_idx[j])
            if li >= 0 and t >= li - 1 and li < T - 1:
                p["pending_exit"] = True
                p["exit_reason"] = "DELIST_END"
                continue

            hold_d = t - p["entry_t"] + 1
            c_t = float(env.ac_ff[t, j])
            ret_c = c_t / p["entry_px"] - 1.0
            peak_c = p["peak_c"]
            peak_ret = p["peak_ret"]
            ep = exits_cfg.get(p["mode"], {"type": "Fixed", "H": 15})
            etype = ep.get("type", "Fixed")

            trig = False
            reason = ""
            if p["mode"].startswith("MODE_3"):
                tgt_h = int(ep.get("H", 5))
                if hold_d >= tgt_h:
                    trig, reason = True, f"TIME_{tgt_h}D"
                elif t + 1 < T and tmt_r20[t + 1] < -0.08:
                    trig, reason = True, "TMT_OVERSOLD_REV_TECH"
            elif etype == "Fixed":
                tgt_h = int(ep.get("H", 15))
                s_min = float(ep.get("sniper_min_ret", 0.12))
                if (use_w6 or use_ind_exit) and ret_c >= s_min:
                    hit, rsn = _eval_w6_and_ind(env, t, j, ret_c, c_t, use_w6, use_ind_exit)
                    if hit:
                        trig, reason = True, rsn
                if not trig:
                    if use_ma30_guard and ep.get("ma30_ext", False) and hold_d >= tgt_h:
                        max_ext_h = int(ep.get("ma30_max_h", tgt_h + 15))
                        if ret_c >= 0.05 and env.ab30[t, j] and hold_d < max_ext_h and (c_t > peak_c * 0.88):
                            pass  # Hold cleanly above MA30 to prevent premature shakeout!
                        else:
                            trig, reason = True, f"MA30_EXT_{tgt_h}d" if hold_d > tgt_h else f"Fixed_{tgt_h}d"
                    elif hold_d >= tgt_h:
                        trig, reason = True, f"Fixed_{tgt_h}d"
            else:
                chk_d = int(ep.get("chk_day", 20))
                promo_ret = float(ep.get("promo_ret", 0.02))
                floor_ret = float(ep.get("floor_ret", 0.03))
                trail = float(ep.get("trail", 0.18))
                max_h = int(ep.get("max_hold", 100))
                cat_sl = float(ep.get("cat_sl", 0.99))
                s_min = float(ep.get("sniper_min_ret", 0.18))
                r1_trig = float(ep.get("ratch_trig", 0.10))
                r1_floor = float(ep.get("ratch_floor", 0.045))
                req_ma_promo = bool(ep.get("req_ma_promo", False))
                ma_conf = int(ep.get("ma_conf", 0))

                if ret_c <= -cat_sl:
                    trig, reason = True, "ASYM_CAT_SL"
                elif bear_cut_weak and (t + 1 < T) and (str(states[t + 1]) == "STATE_4_BEAR_FREEZE_CASH") and (not p["promoted"]) and hold_d >= 5 and ret_c < 0.03 and (not env.ab20[t, j]):
                    trig, reason = True, "BEAR_CUT_WEAK"
                elif (use_w6 or use_ind_exit) and ret_c >= max(s_min, 0.15 if not p["promoted"] else s_min):
                    hit, rsn = _eval_w6_and_ind(env, t, j, ret_c, c_t, use_w6, use_ind_exit)
                    if hit:
                        trig, reason = True, rsn

                if not trig and peak_ret >= r1_trig and ret_c <= r1_floor:
                    # L4b MA30 anti-early-sell guard: if still strong above MA30 & ret >= floor_ret, keep trailing rather than shaking out on noise
                    if not (use_ma30_guard and ep.get("ma30_ratch_shield", False) and env.ab30[t, j] and ret_c >= floor_ret):
                        trig, reason = True, "RATCHET_LOCK"

                if not trig and not p["promoted"] and hold_d >= chk_d:
                    ma_ok = True if (not req_ma_promo) else bool(env.ab20[t, j] or env.ab10[t, j])
                    if ret_c >= promo_ret and ma_ok:
                        p["promoted"] = True
                        p["below_ma_streak"] = 0
                    else:
                        trig, reason = True, f"ASYM_BASE_{chk_d}d"

                if not trig and p["promoted"]:
                    eff_floor = floor_ret
                    if peak_ret >= 0.35:
                        eff_floor = max(eff_floor, 0.15)
                    if peak_ret >= 0.65:
                        eff_floor = max(eff_floor, 0.32)
                    eff_trail = max(trail, 0.20) if (use_ma30_guard and ep.get("ma30_widen", False) and env.ab30[t, j] and ret_c >= 0.08) else trail
                    if ret_c <= eff_floor:
                        trig, reason = True, f"ASYM_FLOOR_{int(round(eff_floor*100))}"
                    elif c_t <= peak_c * (1.0 - eff_trail):
                        trig, reason = True, f"ASYM_TRAIL_{int(round(trail*100))}"
                    elif hold_d >= max_h:
                        trig, reason = True, f"ASYM_MAX_{max_h}d"
                    elif ma_conf > 0:
                        p["below_ma_streak"] = 0 if env.ab20[t, j] else (p["below_ma_streak"] + 1)
                        if p["below_ma_streak"] >= ma_conf and ret_c < 0.45:
                            trig, reason = True, "ASYM_MA20"

            if trig:
                p["pending_exit"] = True
                p["exit_reason"] = reason

    tr_df = pd.DataFrame(trades)
    return {
        "nav": daily_nav,
        "trades": tr_df,
        "ks_killed_cnt": ks_killed_cnt,
        "apr_killed_cnt": apr_killed_cnt,
    }
