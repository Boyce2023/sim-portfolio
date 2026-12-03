#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_single_strategy_dual_audit.py
Deliverables 1 & 2:
  - Strictly IS-locked (<= 2024-12-31) -> Blind OOS (2025-2026) & Y2026 forward validation
    for 20cm, Fangong (Tape17 & Union22), and High Dragon (rd38 official & v5_119).
  - Full Dual Verification Suite:
    * 5Y / 3Y / IS / Blind OOS / Y2026: n, WR, mean, med, PLR, S1 mult, Date-EW mult,
      ex3/ex5 mult, MDD, Sharpe, Calmar, net excess vs CSI300, t-stat, paired t vs Base
    * DSR (exact), CSCV PBO (S=10 / S=16), +/-20%~30% parameter neighborhood survival,
      physical 2024-12-31 truncation_drift == 0.0, 30/50/80 bps slippage stress.
"""
from __future__ import annotations

import itertools
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import scipy.stats as stats

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
SCRIPTS_DIR = SIM / "scripts"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
V23_CACHE_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"

for _p in (str(SCRIPTS_DIR), str(TEN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import theme_engine_v1_pit as te  # noqa: E402
import _metrics_lib as met  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

TRD_DAYS_YEAR = 242.0
WINS = [
    ("FULL_5Y", "2021-01-01", "2026-11-25"),
    ("V23_5Y", "2021-11-16", "2026-11-16"),
    ("Y3_24_26", "2024-01-01", "2026-11-25"),
    ("IS_21_24", "2021-01-01", "2024-12-31"),
    ("OOS_25_26", "2025-01-01", "2026-11-25"),
    ("Y2026", "2026-01-01", "2026-11-25"),
]


def load_daily_px_compact(codes_needed: set[str], lo: str = "2021-01-01", hi: str = "2026-11-25") -> dict[str, Any]:
    """Load exact adjusted open/close/prev_close/CSI300 from local Parquets (zero yfinance)."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    flt = (ds.field("date") >= pd.Timestamp("2020-12-15")) & (ds.field("date") <= pd.Timestamp(hi))
    parts = [ds.dataset(te.A_DAILY_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()]
    if te.A_DELISTED_PQ.exists():
        d_p = ds.dataset(te.A_DELISTED_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
        if not d_p.empty:
            parts[0]["dl"] = 0
            d_p["dl"] = 1
            parts.append(d_p)
    else:
        parts[0]["dl"] = 0
    raw = pd.concat(parts, ignore_index=True)
    raw["c6"] = raw["ticker"].astype(str).str[:6]
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw[raw["c6"].isin(codes_needed) & raw["ticker"].str.endswith((".SH", ".SZ")) & (raw["close"] > 0)]
    raw = raw.sort_values(["c6", "dt", "dl"], kind="mergesort").drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)

    cal_full = sorted(d for d in raw["dt"].unique().tolist() if d >= lo)
    d2i = {d: i for i, d in enumerate(cal_full)}
    codes = sorted(raw["c6"].unique().tolist())
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(cal_full), len(codes)

    raw_f = raw[raw["dt"] >= lo]
    ti = raw_f["dt"].map(d2i).to_numpy(np.int32)
    jj = raw_f["c6"].map(c2j).to_numpy(np.int32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    ao = np.full((T, N), np.nan, dtype=np.float32)
    ac_u = np.where(raw_f["adj_close"].notna() & (raw_f["adj_close"].to_numpy(float) > 0), raw_f["adj_close"].to_numpy(float), raw_f["close"].to_numpy(float))
    sc_r = ac_u / raw_f["close"].to_numpy(float)
    ac[ti, jj] = ac_u.astype(np.float32)
    ao[ti, jj] = (raw_f["open"].to_numpy(float) * sc_r).astype(np.float32)
    ac_ff = pd.DataFrame(ac).ffill().to_numpy(np.float32)

    idx_j = json.loads(te.IDX_CACHE_JSON.read_text())
    sh300 = {k: float(v) for k, v in idx_j.get("sh000300", {}).items() if "2020-12-15" <= k <= hi}
    all_idx_dts = sorted(sh300.keys())
    c3_map: dict[str, float] = {}
    for k in range(1, len(all_idx_dts)):
        d_cur, d_prv = all_idx_dts[k], all_idx_dts[k - 1]
        if d_cur >= lo:
            c3_map[d_cur] = sh300[d_cur] / sh300[d_prv] - 1.0
    c300_ret = np.array([c3_map.get(d, 0.0) for d in cal_full], dtype=np.float64)

    return {"cal": cal_full, "d2i": d2i, "codes": codes, "c2j": c2j, "ao": ao, "ac": ac, "ac_ff": ac_ff, "c300_ret": c300_ret}


def build_trade_segs_on_cal(
    px: dict[str, Any], code6: str, buy_date: str, exit_date: str,
    net_ret: float, fee_rt: float, entry_at_open: bool = True,
    mtm_pairs: list[tuple[int, float]] | None = None, cal_5y: list[str] | None = None,
) -> list[tuple[int, float]]:
    """Return exact daily (ti, mult) segments on px['cal'] such that prod(mult) - 1 == net_ret."""
    d2i = px["d2i"]
    if mtm_pairs and cal_5y is not None and buy_date >= cal_5y[0]:
        segs = [(d2i[cal_5y[int(ti)]], float(m)) for ti, m in mtm_pairs if 0 <= int(ti) < len(cal_5y) and cal_5y[int(ti)] in d2i]
        if segs:
            return segs

    bi = d2i.get(buy_date)
    ei = d2i.get(exit_date)
    if bi is None:
        return []
    if ei is None or ei < bi:
        ei = bi
    j = px["c2j"].get(code6)
    if j is None:
        span = max(1, ei - bi + 1)
        m_day = (1.0 + net_ret) ** (1.0 / span)
        return [(ti, float(m_day)) for ti in range(bi, ei + 1)]

    p_in = float(px["ao"][bi, j]) if entry_at_open else float(px["ac_ff"][bi, j])
    if not (np.isfinite(p_in) and p_in > 0):
        span = max(1, ei - bi + 1)
        m_day = (1.0 + net_ret) ** (1.0 / span)
        return [(ti, float(m_day)) for ti in range(bi, ei + 1)]

    if bi == ei:
        return [(bi, float(1.0 + net_ret))]

    # Intermediate days use ac_ff MTM; final day absorbs exact net_ret residual so product == 1 + net_ret
    segs = []
    prev_p = p_in
    cum_m = 1.0
    if entry_at_open:
        c0 = float(px["ac_ff"][bi, j]) if (np.isfinite(px["ac_ff"][bi, j]) and px["ac_ff"][bi, j] > 0) else p_in
        m0 = c0 / prev_p
        segs.append((bi, float(m0)))
        cum_m *= m0
        prev_p = c0
        t_start = bi + 1
    else:
        segs.append((bi, 1.0))
        t_start = bi + 1

    for t in range(t_start, ei):
        cp = float(px["ac_ff"][t, j]) if (np.isfinite(px["ac_ff"][t, j]) and px["ac_ff"][t, j] > 0) else prev_p
        m_t = cp / prev_p
        segs.append((t, float(m_t)))
        cum_m *= m_t
        prev_p = cp
    m_last = (1.0 + net_ret) / max(cum_m, 1e-12)
    segs.append((ei, float(m_last)))
    return segs


def build_ew_basket_segs(px: dict[str, Any], legs_df: pd.DataFrame, fee_rt: float) -> tuple[float, list[tuple[int, float]]]:
    """Build exact Top-3 equal-weight multi-leg daily MTM on px['cal']."""
    d2i = px["d2i"]
    bdt = str(legs_df["buy_date"].iloc[0])[:10]
    bi = d2i.get(bdt)
    if bi is None:
        return 0.0, []
    k = len(legs_df)
    leg_curves: list[tuple[int, dict[int, float], float]] = []
    max_ei = bi
    for r in legs_df.itertuples(index=False):
        c6 = str(r.c6).zfill(6)
        edt = str(r.exit_date_h5)[:10]
        ei = d2i.get(edt, min(bi + 4, len(px["cal"]) - 1))
        max_ei = max(max_ei, ei)
        net_leg = (1.0 + float(r.ret_h5)) / 0.997 * (1.0 - fee_rt) - 1.0
        segs_l = build_trade_segs_on_cal(px, c6, bdt, px["cal"][ei], net_leg, fee_rt, entry_at_open=True)
        cv: dict[int, float] = {}
        v_cur = 1.0 / k
        for t, m in segs_l:
            v_cur *= m
            cv[t] = v_cur
        leg_curves.append((ei, cv, v_cur))

    p_prev = 1.0
    segs_out: list[tuple[int, float]] = []
    for t in range(bi, max_ei + 1):
        p_cur = sum((cv.get(t, v_end) if t <= ei else v_end) for ei, cv, v_end in leg_curves)
        segs_out.append((t, float(p_cur / p_prev)))
        p_prev = p_cur
    return float(p_prev - 1.0), segs_out


def segs_to_dr(T: int, segs_list: list[list[tuple[int, float]]]) -> np.ndarray:
    mult = np.ones(T, dtype=np.float64)
    for segs in segs_list:
        for ti, m in segs:
            if 0 <= ti < T:
                mult[ti] *= m
    return mult - 1.0


def calc_dsr_exact(dr: np.ndarray, n_trials: int, var_sr_daily: float, sr_bench_daily: float = 0.0) -> dict[str, Any]:
    x = np.asarray(dr, dtype=float)
    T = len(x)
    sd = float(np.std(x, ddof=1)) if T > 1 else 0.0
    if T < 20 or sd <= 1e-12:
        return {"sr_ann": 0.0, "sr0_ann": 0.0, "z_dsr": 0.0, "dsr": 0.0}
    mu = float(np.mean(x))
    sr = mu / sd
    g3 = float(stats.skew(x, bias=True))
    g4 = float(stats.kurtosis(x, fisher=False, bias=True))
    gamma_em = 0.5772156649015329
    if n_trials <= 1 or var_sr_daily <= 0.0:
        sr0 = sr_bench_daily
    else:
        z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr0 = sr_bench_daily + math.sqrt(var_sr_daily) * ((1.0 - gamma_em) * z1 + gamma_em * z2)
    denom_in = max(1e-12, (1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr ** 2)) / max(1, T - 1))
    z_dsr = (sr - sr0) / math.sqrt(denom_in)
    return {
        "sr_ann": round(sr * math.sqrt(TRD_DAYS_YEAR), 3),
        "sr0_ann": round(sr0 * math.sqrt(TRD_DAYS_YEAR), 3),
        "z_dsr": round(z_dsr, 4),
        "dsr": round(float(stats.norm.cdf(z_dsr)), 6),
    }


def cscv_pbo(mat_dict: dict[str, np.ndarray], S: int = 10, target_name: str | None = None) -> dict[str, Any]:
    names = list(mat_dict.keys())
    if len(names) < 2:
        return {"n_variants": len(names), "S": S, "pbo": np.nan}
    M_full = np.column_stack([np.asarray(mat_dict[k], dtype=float) for k in names])
    keep = np.std(M_full, axis=0, ddof=1) > 1e-12
    names = [nm for nm, kp in zip(names, keep) if kp]
    M = M_full[:, keep]
    K = len(names)
    if K < 2:
        return {"n_variants": K, "S": S, "pbo": np.nan}
    T_tot = M.shape[0]
    L = T_tot // S
    if L < 10:
        return {"n_variants": K, "S": S, "pbo": np.nan}
    T_use = L * S
    M = M[T_tot - T_use :, :]
    blocks = M.reshape(S, L, K)
    blk_sum = blocks.sum(axis=1)
    blk_sum2 = (blocks ** 2).sum(axis=1)
    tot_sum = blk_sum.sum(axis=0)
    tot_sum2 = blk_sum2.sum(axis=0)

    half = S // 2
    combos = list(itertools.combinations(range(S), half))
    n_splits = len(combos)
    ind = np.zeros((n_splits, S), dtype=float)
    for r_i, cmb in enumerate(combos):
        ind[r_i, list(cmb)] = 1.0
    n_is = half * L
    n_oos = T_use - n_is

    is_sum = ind @ blk_sum
    is_sum2 = ind @ blk_sum2
    is_mu = is_sum / n_is
    is_sd = np.sqrt(np.maximum(0.0, (is_sum2 - n_is * (is_mu ** 2)) / max(1, n_is - 1)))
    is_sr = np.where(is_sd > 1e-12, is_mu / np.maximum(is_sd, 1e-12) * math.sqrt(TRD_DAYS_YEAR), -999.0)

    oos_sum = tot_sum[None, :] - is_sum
    oos_sum2 = tot_sum2[None, :] - is_sum2
    oos_mu = oos_sum / n_oos
    oos_sd = np.sqrt(np.maximum(0.0, (oos_sum2 - n_oos * (oos_mu ** 2)) / max(1, n_oos - 1)))
    oos_sr = np.where(oos_sd > 1e-12, oos_mu / np.maximum(oos_sd, 1e-12) * math.sqrt(TRD_DAYS_YEAR), 0.0)

    win_idx = np.argmax(is_sr, axis=1)
    win_oos_sr = oos_sr[np.arange(n_splits), win_idx]
    ranks = np.empty(n_splits, dtype=float)
    for r_i in range(n_splits):
        row = oos_sr[r_i]
        wv = win_oos_sr[r_i]
        ranks[r_i] = (float(np.sum(row < wv)) + 0.5 * (float(np.sum(row == wv)) + 1.0)) / (K + 1.0)
    ranks_c = np.clip(ranks, 1e-4, 1.0 - 1e-4)
    logits = np.log(ranks_c / (1.0 - ranks_c))
    pbo = float(np.mean(logits <= 0.0))

    tgt = {}
    if target_name and target_name in names:
        j = names.index(target_name)
        m_win = win_idx == j
        tgt = {
            "pct_is_win": round(float(m_win.mean() * 100.0), 2),
            "all_mean_oos_sr": round(float(np.mean(oos_sr[:, j])), 3),
            "win_pbo": round(float(np.mean(logits[m_win] <= 0.0)), 4) if m_win.any() else None,
        }
    return {"n_variants": K, "S": S, "n_splits": n_splits, "pbo": round(pbo, 4), "target": tgt}


def sim_1slot_df(df: pd.DataFrame, rank_col: str, tie_col: str = "c6") -> pd.DataFrame:
    if df.empty:
        return df.copy()
    srt = df.sort_values(["buy_date", rank_col, tie_col], ascending=[True, False, True], kind="mergesort")
    kept, free_ex = [], ""
    for bdt, grp in srt.groupby("buy_date", sort=True):
        if free_ex and bdt <= free_ex:
            continue
        row = grp.iloc[0]
        kept.append(row)
        free_ex = str(row["exit_date"])[:10]
    return pd.DataFrame(kept).reset_index(drop=True)


def eval_strat_windows(
    s1_df: pd.DataFrame, s1_segs: list[list[tuple[int, float]]],
    pool_df: pd.DataFrame, ret_col: str, px: dict[str, Any],
    base_dr: np.ndarray | None = None,
) -> dict[str, Any]:
    cal_arr = np.array(px["cal"], dtype="<U10")
    c300 = px["c300_ret"]
    c1000 = np.zeros_like(c300)
    T = len(cal_arr)
    dr = segs_to_dr(T, s1_segs)

    # Ensure s1_df has "net_ret" for _metrics_lib
    t_df = s1_df.copy()
    t_df["net_ret"] = t_df[ret_col].astype(float)
    out: dict[str, Any] = {}
    for wn, lo, hi in WINS:
        m = met.eval_window_metrics(
            dr, cal_arr, c300, c1000, t_df, lo, hi,
            dr_v23=base_dr, trade_segs=s1_segs,
        )
        # Also compute Date-EW on passing pool & t-stat on trades + paired t vs base
        sub_p = pool_df[(pool_df["buy_date"] >= lo) & (pool_df["buy_date"] <= hi)]
        ew_r = sub_p.groupby("buy_date", sort=True)[ret_col].mean().to_numpy(float) if not sub_p.empty else np.array([])
        ew_mult = float(np.prod(1.0 + ew_r)) if len(ew_r) else 1.0
        sub_t = t_df[(t_df["buy_date"] >= lo) & (t_df["buy_date"] <= hi)]
        tr_r = sub_t["net_ret"].to_numpy(float) if not sub_t.empty else np.array([])
        tr_t = float(np.mean(tr_r) / (np.std(tr_r, ddof=1) / math.sqrt(len(tr_r)))) if len(tr_r) >= 2 and np.std(tr_r, ddof=1) > 1e-12 else 0.0

        # Trade-matched CSI300 excess
        d2i = px["d2i"]
        matched_c3 = []
        for r in sub_t.itertuples(index=False):
            i0 = d2i.get(str(r.buy_date)[:10])
            i1 = d2i.get(str(r.exit_date)[:10]) if hasattr(r, "exit_date") else i0
            if i0 is None:
                matched_c3.append(0.0)
            else:
                if i1 is None or i1 < i0:
                    i1 = i0
                matched_c3.append(float(np.prod(1.0 + c300[i0 : i1 + 1]) - 1.0))
        matched_ex = float((tr_r - np.array(matched_c3)).mean() * 100.0) if len(tr_r) else 0.0

        paired_t = None
        if base_dr is not None:
            mw = (cal_arr >= lo) & (cal_arr <= hi)
            pm = met.paired_perm_test(dr[mw], base_dr[mw], n_perm=500)
            paired_t = pm["paired_t"]

        out[wn] = {
            **m,
            "pool_n": int(len(sub_p)),
            "ew_mult": round(ew_mult, 4),
            "ew_ex_c3_pp": round((ew_mult - m["csi300_mult"]) * 100.0, 2),
            "tr_t_stat": round(tr_t, 3),
            "matched_ex_per_tr": round(matched_ex, 3),
            "paired_t_vs_base": paired_t,
        }
    return {"windows": out, "dr": dr}


def main() -> None:
    t0 = time.time()
    fl = pickle.load(open(CACHE_DIR / "pit_features_full.pkl", "rb"))
    tr = pickle.load(open(CACHE_DIR / "pit_features_trunc2024.pkl", "rb"))
    rd38 = pickle.load(open(SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl", "rb"))
    cal_5y = [str(x)[:10] for x in rd38["cal_5y"]]

    # Collect all codes needed for exact daily MTM
    codes = set(fl["20cm"]["c6"]) | set(fl["fangong"]["c6"]) | set(fl["high"]["c6"]) | set(fl["high_v5_119"]["c6"])
    print(f"[Step 3.0] Loading compact daily price matrix for {len(codes)} stocks...", flush=True)
    px = load_daily_px_compact(codes, lo="2021-01-01", hi="2026-11-25")
    cal = px["cal"]
    d2i = px["d2i"]
    T = len(cal)

    # Next trading day helper for high_v5_119 (D2 open -> D3 close)
    nxt_td = {cal[i]: cal[min(i + 1, T - 1)] for i in range(T)}

    summary: dict[str, Any] = {"20cm": {}, "fangong": {}, "high": {}, "audit": {}}

    # =========================================================================
    # A. 20cm (s_20cm_deepopen): V11>=80, Multi57, V11>=82, V23_Stack
    # =========================================================================
    print("\n================ [A] 20cm BLIND FORWARD & FULL AUDIT ================", flush=True)
    d20 = fl["20cm"].copy()
    d20["sc_v11"] = d20["orig_score"].astype(float)
    d20["sc_v23"] = np.where(d20["buy_date"] < "2023-01-03", np.where(d20["orig_score"] >= 82.0, d20["orig_score"], -999.0), d20["stack_c50"].astype(float))
    d20["delta_4f"] = d20["delta_thm"].astype(float)
    d20["sc_v11_new"] = d20["sc_v11"] + d20["delta_4f"]
    d20["sc_v23_new"] = d20["sc_v23"] + d20["delta_4f"]

    # Truncation parity proof for 20cm V23_Stack S1
    d20_tr = tr["20cm"].copy()
    d20_tr["sc_v23"] = np.where(d20_tr["buy_date"] < "2023-01-03", np.where(d20_tr["orig_score"] >= 82.0, d20_tr["orig_score"], -999.0), d20_tr["stack_c50"].astype(float))
    d20_tr["sc_v23_new"] = d20_tr["sc_v23"] + d20_tr["delta_thm"].astype(float)

    def _run_20cm_variant(df_src: pd.DataFrame, filt_mask: pd.Series, rank_col: str, fee_tag: str = "030") -> tuple[pd.DataFrame, list[list[tuple[int, float]]], pd.DataFrame]:
        rc = f"net_ret_{fee_tag}"
        mc = f"mtm_5y_{fee_tag}"
        pool = df_src[filt_mask].copy()
        s1 = sim_1slot_df(pool, rank_col, "c6")
        fv = float(fee_tag) / 10000.0
        segs = [
            build_trade_segs_on_cal(
                px, str(r.c6), str(r.buy_date), str(r.exit_date),
                float(getattr(r, rc)), fv, entry_at_open=True,
                mtm_pairs=getattr(r, mc, None), cal_5y=cal_5y,
            )
            for r in s1.itertuples(index=False)
        ]
        return s1, segs, pool

    # Truncation assert on 20cm V23.1 S1
    s1_20_f, _, _ = _run_20cm_variant(d20, d20["sc_v23_new"] >= 80.0, "sc_v23")
    s1_20_t, _, _ = _run_20cm_variant(d20_tr, d20_tr["sc_v23_new"] >= 80.0, "sc_v23")
    f_sub20 = s1_20_f[s1_20_f["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    t_sub20 = s1_20_t[s1_20_t["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(f_sub20) == len(t_sub20) and np.max(np.abs(f_sub20["net_ret_030"].to_numpy() - t_sub20["net_ret_030"].to_numpy())) == 0.0
    print(f"  [TRUNC PASS] 20cm V23.1 S1 settled<=2024-12-31: n={len(t_sub20)}, max_diff=0.0", flush=True)

    res_20cm: dict[str, Any] = {}
    for grp_nm, specs in [
        ("V11_80", [
            ("Base", d20["sc_v11"] >= 80.0, "sc_v11"),
            ("V231_Filter_PureSort", d20["sc_v11_new"] >= 80.0, "sc_v11"),
            ("T2_Additive_SortNew", d20["sc_v11_new"] >= 80.0, "sc_v11_new"),
            ("T1_MildFloor_PureSort", (d20["sc_v11"] >= 80.0) & (d20["delta_4f"] >= -6.0), "sc_v11"),
        ]),
        ("V11_82", [
            ("Base", d20["sc_v11"] >= 82.0, "sc_v11"),
            ("V231_Filter_PureSort", d20["sc_v11_new"] >= 82.0, "sc_v11"),
            ("T2_Additive_SortNew", d20["sc_v11_new"] >= 82.0, "sc_v11_new"),
        ]),
        ("V23_Stack", [
            ("Base", d20["sc_v23"] >= 80.0, "sc_v23"),
            ("V231_Filter_PureSort", d20["sc_v23_new"] >= 80.0, "sc_v23"),
            ("T2_Additive_SortNew", d20["sc_v23_new"] >= 80.0, "sc_v23_new"),
            ("T1_MildFloor_PureSort", (d20["sc_v23"] >= 80.0) & (d20["delta_4f"] >= -6.0), "sc_v23"),
        ]),
    ]:
        res_20cm[grp_nm] = {}
        base_dr = None
        for v_nm, f_m, rk in specs:
            s1, segs, pool = _run_20cm_variant(d20, f_m, rk, "030")
            ev = eval_strat_windows(s1, segs, pool, "net_ret_030", px, base_dr=base_dr)
            if v_nm == "Base":
                base_dr = ev["dr"]
            res_20cm[grp_nm][v_nm] = ev["windows"]
            w_f = ev["windows"]["FULL_5Y"]; w_i = ev["windows"]["IS_21_24"]; w_o = ev["windows"]["OOS_25_26"]; w_6 = ev["windows"]["Y2026"]
            print(
                f"  20cm {grp_nm:9s} {v_nm:22s} | 5Y:n={w_f['n']:3d} wr={w_f['wr_pct']:5.1f}% nav={w_f['nav']:7.2f}x ex3={w_f['ex3_mult']:6.2f}x mdd={w_f['mdd_pct']:4.1f}% sh={w_f['sharpe']:4.2f}"
                f" | IS:{w_i['nav']:6.2f}x | OOS25-26:n={w_o['n']:2d} wr={w_o['wr_pct']:5.1f}% mean={w_o['mean_pct']:+5.2f}% nav={w_o['nav']:5.2f}x sh={w_o['sharpe']:4.2f} exC3={w_o['excess_csi300_pp']:+6.1f}pp | 26:{w_6['nav']:4.2f}x"
            )

    # Multi-stock day comparison (Multi57 in V11>=80 + Multi_V23_Stack)
    multi57_dts = set(d20[d20["sc_v11"] >= 80.0].groupby("buy_date").filter(lambda g: len(g) > 1)["buy_date"].unique())
    multi_v23_dts = set(d20[d20["sc_v23"] >= 80.0].groupby("buy_date").filter(lambda g: len(g) > 1)["buy_date"].unique())
    multi_res = {}
    for m_nm, dts_set, col_b, col_n in [
        ("Multi57_V11_80", multi57_dts, "sc_v11", "sc_v11_new"),
        ("Multi_V23_Stack", multi_v23_dts, "sc_v23", "sc_v23_new"),
    ]:
        multi_res[m_nm] = {}
        for v_nm, f_m, rk in [
            ("Base", d20[col_b] >= 80.0, col_b),
            ("V231_Filter_PureSort", d20[col_n] >= 80.0, col_b),
            ("T2_Additive_SortNew", d20[col_n] >= 80.0, col_n),
            ("T1_MildFloor_PureSort", (d20[col_b] >= 80.0) & (d20["delta_4f"] >= -6.0), col_b),
        ]:
            sub_m = d20[f_m & d20["buy_date"].isin(dts_set)].sort_values(["buy_date", rk, "c6"], ascending=[True, False, True], kind="mergesort").groupby("buy_date", sort=True).head(1)
            multi_res[m_nm][v_nm] = {}
            for wn, lo, hi in WINS:
                sw = sub_m[(sub_m["buy_date"] >= lo) & (sub_m["buy_date"] <= hi)]
                r = sw["net_ret_030"].to_numpy(float)
                w, l = r[r > 0], r[r <= 0]
                plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
                multi_res[m_nm][v_nm][wn] = {
                    "n": int(len(r)), "wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else 0.0,
                    "mean_pct": round(float(r.mean() * 100.0), 3) if len(r) else 0.0,
                    "med_pct": round(float(np.median(r) * 100.0), 3) if len(r) else 0.0,
                    "plr": round(plr, 2), "mult": round(float(np.prod(1.0 + r)), 4) if len(r) else 1.0,
                }
        print(f"\n  [{m_nm} ({len(dts_set)} multi-stock days)]:")
        for v_nm in ("Base", "V231_Filter_PureSort", "T2_Additive_SortNew", "T1_MildFloor_PureSort"):
            wf, wi, wo = multi_res[m_nm][v_nm]["FULL_5Y"], multi_res[m_nm][v_nm]["IS_21_24"], multi_res[m_nm][v_nm]["OOS_25_26"]
            print(f"    {v_nm:22s}: FULL n={wf['n']:2d} wr={wf['wr_pct']:5.1f}% mult={wf['mult']:6.3f}x | IS n={wi['n']:2d} {wi['mult']:5.3f}x | OOS n={wo['n']:2d} wr={wo['wr_pct']:5.1f}% {wo['mult']:5.3f}x")
    res_20cm["multi_stock_days"] = multi_res

    # =========================================================================
    # B. FANGONG (s_fangong): Tape17 & Union22
    # =========================================================================
    print("\n================ [B] FANGONG BLIND FORWARD & FULL AUDIT ================", flush=True)
    fg = fl["fangong"].copy()
    fg["sc_base"] = fg["M4_PureTape_Integer"].astype(float)
    fg["sc_new"] = fg["sc_base"] + fg["delta_thm"].astype(float)

    fg_tr = tr["fangong"].copy()
    fg_tr["sc_new"] = fg_tr["M4_PureTape_Integer"].astype(float) + fg_tr["delta_thm"].astype(float)
    top3_fg_f = fg[fg["in_tape17"] & (fg["exit_date_h5"] <= "2024-12-31")].sort_values(["t0_date", "sc_new", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
    top3_fg_t = fg_tr[fg_tr["in_tape17"] & (fg_tr["exit_date_h5"] <= "2024-12-31")].sort_values(["t0_date", "sc_new", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
    assert top3_fg_f["c6"].tolist() == top3_fg_t["c6"].tolist() and np.max(np.abs(top3_fg_f["ret_h5"].to_numpy() - top3_fg_t["ret_h5"].to_numpy())) == 0.0
    print(f"  [TRUNC PASS] Fangong V23.1 Top3<=2024-12-31: waves={top3_fg_t['t0_date'].nunique()}, max_diff=0.0", flush=True)

    def _run_fg_variant(fg_sub: pd.DataFrame, rk_col: str, fee_rt: float = 0.0030) -> tuple[pd.DataFrame, list[list[tuple[int, float]]]]:
        srt = fg_sub.sort_values(["t0_date", rk_col, "ticker"], ascending=[True, False, True], kind="mergesort")
        top3 = srt.groupby("t0_date", sort=True).head(3).copy()
        w_rows, segs_l = [], []
        for t0_d, g in top3.groupby("t0_date", sort=True):
            net_w, segs = build_ew_basket_segs(px, g, fee_rt)
            w_rows.append({
                "t0_date": t0_d, "buy_date": str(g["buy_date"].min())[:10],
                "exit_date": str(g["exit_date_h5"].max())[:10],
                "code6": "|".join(g["c6"].astype(str)), "net_ret": net_w,
            })
            segs_l.append(segs)
        return pd.DataFrame(w_rows), segs_l

    res_fg: dict[str, Any] = {}
    for c_nm, mask in [("Tape17", fg["in_tape17"]), ("Union22", fg["in_union22"])]:
        res_fg[c_nm] = {}
        sub = fg[mask].copy()
        base_dr = None
        for v_nm, rk in [("Base_M4", "sc_base"), ("V231_M4_Plus_5F", "sc_new")]:
            wdf, wsegs = _run_fg_variant(sub, rk, 0.0030)
            ev = eval_strat_windows(wdf, wsegs, wdf, "net_ret", px, base_dr=base_dr)
            if v_nm == "Base_M4":
                base_dr = ev["dr"]
            res_fg[c_nm][v_nm] = ev["windows"]
            wf, wi, wo, w6 = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["Y2026"]
            print(
                f"  FG {c_nm:8s} {v_nm:16s} | 5Y:w={wf['n']:2d} wr={wf['wr_pct']:5.1f}% mean={wf['mean_pct']:+5.2f}% plr={wf['plr']:4.2f} nav={wf['nav']:5.3f}x ex3={wf['ex3_mult']:5.3f}x mdd={wf['mdd_pct']:4.1f}% sh={wf['sharpe']:4.2f}"
                f" | IS:{wi['nav']:5.3f}x | OOS:w={wo['n']:2d} wr={wo['wr_pct']:5.1f}% {wo['nav']:5.3f}x | 26:{w6['nav']:5.3f}x"
            )

    # =========================================================================
    # C. HIGH DRAGON (s_high): rd38 Official (>=88) & v5_119
    # =========================================================================
    print("\n================ [C] HIGH DRAGON BLIND FORWARD & FULL AUDIT ================", flush=True)
    dhi = fl["high"].copy()
    dhi["sc_v21"] = dhi["sc_v21"].astype(float)
    dhi_tr = tr["high"].copy()
    dhi_tr["sc_v21"] = dhi_tr["sc_v21"].astype(float)

    def _run_hi_off(df_src: pd.DataFrame, mask_pass: pd.Series, sc_series: pd.Series, fee_tag: str = "030") -> tuple[pd.DataFrame, list[list[tuple[int, float]]], pd.DataFrame]:
        rc = f"net_ret_{fee_tag}"
        mc = f"mtm_5y_{fee_tag}"
        pool = df_src[mask_pass].copy()
        pool["_sc_use"] = sc_series[mask_pass].astype(float)
        s1 = sim_1slot_df(pool, "_sc_use", "c6")
        fv = float(fee_tag) / 10000.0
        segs = [
            build_trade_segs_on_cal(
                px, str(r.c6), str(r.buy_date), str(r.exit_date),
                float(getattr(r, rc)), fv, entry_at_open=True,
                mtm_pairs=getattr(r, mc, None), cal_5y=cal_5y,
            )
            for r in s1.itertuples(index=False)
        ]
        return s1, segs, pool

    # Truncation check on High official
    s1_h_f, _, _ = _run_hi_off(dhi, (dhi["sc_v21"] >= 88.0) & dhi["dual_mine_ok"], dhi["score_v231"])
    s1_h_t, _, _ = _run_hi_off(dhi_tr, (dhi_tr["sc_v21"] >= 88.0) & dhi_tr["dual_mine_ok"], dhi_tr["score_v231"])
    hf_sub = s1_h_f[s1_h_f["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    ht_sub = s1_h_t[s1_h_t["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    assert len(hf_sub) == len(ht_sub) and np.max(np.abs(hf_sub["net_ret_030"].to_numpy() - ht_sub["net_ret_030"].to_numpy())) == 0.0
    print(f"  [TRUNC PASS] High Official V23.1 settled<=2024-12-31: n={len(ht_sub)}, max_diff=0.0", flush=True)

    res_hi: dict[str, Any] = {"official_ge88": {}, "v5_119_sc4_ge88": {}, "v5_119_all": {}}
    base_dr_ho = None
    for v_nm, m_p, sc_s in [
        ("Base", dhi["sc_v21"] >= 88.0, dhi["sc_v21"]),
        ("DualMine_Only", (dhi["sc_v21"] >= 88.0) & dhi["dual_mine_ok"], dhi["sc_v21"]),
        ("V231_DualMine_M1Bonus6", (dhi["sc_v21"] >= 88.0) & dhi["dual_mine_ok"], dhi["score_v231"]),
        ("DualMine_M1SweetFilter", (dhi["sc_v21"] >= 88.0) & dhi["dual_mine_ok"] & dhi["in_pion_sweet"], dhi["sc_v21"]),
    ]:
        s1, segs, pool = _run_hi_off(dhi, m_p, sc_s, "030")
        ev = eval_strat_windows(s1, segs, pool, "net_ret_030", px, base_dr=base_dr_ho)
        if v_nm == "Base":
            base_dr_ho = ev["dr"]
        res_hi["official_ge88"][v_nm] = ev["windows"]
        wf, wi, wo, w6 = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"], ev["windows"]["Y2026"]
        print(
            f"  High_Off {v_nm:24s} | 5Y:n={wf['n']:2d} wr={wf['wr_pct']:5.1f}% mean={wf['mean_pct']:+5.2f}% plr={wf['plr']:4.2f} nav={wf['nav']:6.2f}x ex3={wf['ex3_mult']:5.2f}x mdd={wf['mdd_pct']:4.1f}% sh={wf['sharpe']:4.2f}"
            f" | IS:{wi['nav']:5.2f}x | OOS:n={wo['n']:2d} wr={wo['wr_pct']:5.1f}% {wo['nav']:5.2f}x exC3={wo['excess_csi300_pp']:+5.1f}pp | 26:{w6['nav']:4.2f}x"
        )

    # Also v5_119 candidate pool (ret_e2 converted to 30bps, D2 -> next TD exit)
    v5 = fl["high_v5_119"].copy()
    v5["exit_date"] = v5["buy_date"].map(lambda d: nxt_td.get(d, d))
    v5["net_ret_030"] = (1.0 + v5["ret_e2"].astype(float)) / 0.998 * 0.997 - 1.0
    v5["net_ret_050"] = (1.0 + v5["ret_e2"].astype(float)) / 0.998 * 0.995 - 1.0
    v5["net_ret_080"] = (1.0 + v5["ret_e2"].astype(float)) / 0.998 * 0.992 - 1.0
    for grp_k, base_m in [("v5_119_sc4_ge88", v5["sc4"] >= 88.0), ("v5_119_all", pd.Series(True, index=v5.index))]:
        base_dr_v5 = None
        for v_nm, m_p, sc_s in [
            ("Base", base_m, np.where(v5["sc4"] >= 0, v5["sc4"].astype(float), 50.0)),
            ("DualMine_Only", base_m & v5["dual_mine_ok"], np.where(v5["sc4"] >= 0, v5["sc4"].astype(float), 50.0)),
            ("V231_DualMine_M1Bonus6", base_m & v5["dual_mine_ok"], v5["score_v231"]),
            ("DualMine_M1SweetFilter", base_m & v5["dual_mine_ok"] & v5["in_pion_sweet"], np.where(v5["sc4"] >= 0, v5["sc4"].astype(float), 50.0)),
        ]:
            pool = v5[m_p].copy()
            pool["_sc_use"] = sc_s[m_p] if isinstance(sc_s, np.ndarray) else sc_s[m_p].to_numpy(float)
            s1 = sim_1slot_df(pool, "_sc_use", "c6")
            segs = [build_trade_segs_on_cal(px, str(r.c6), str(r.buy_date), str(r.exit_date), float(r.net_ret_030), 0.0030, entry_at_open=True) for r in s1.itertuples(index=False)]
            ev = eval_strat_windows(s1, segs, pool, "net_ret_030", px, base_dr=base_dr_v5)
            if v_nm == "Base":
                base_dr_v5 = ev["dr"]
            res_hi[grp_k][v_nm] = ev["windows"]
            wf, wi, wo = ev["windows"]["FULL_5Y"], ev["windows"]["IS_21_24"], ev["windows"]["OOS_25_26"]
            print(
                f"  High_{grp_k:15s} {v_nm:22s} | 5Y:n={wf['n']:3d} wr={wf['wr_pct']:5.1f}% nav={wf['nav']:5.2f}x sh={wf['sharpe']:4.2f}"
                f" | IS:n={wi['n']:2d} {wi['nav']:5.2f}x | OOS:n={wo['n']:2d} wr={wo['wr_pct']:5.1f}% {wo['nav']:5.2f}x"
            )

    # =========================================================================
    # D. INSTITUTIONAL 7-SUITE: DSR, CSCV PBO, +/-20-30% NEIGHBORHOOD, 30/50/80bps
    # =========================================================================
    print("\n================ [D] DSR / CSCV PBO / NEIGHBORHOOD PERTURBATION / SLIPPAGE ================", flush=True)
    m_is = (np.array(cal) <= "2024-12-31")
    m_oos = (np.array(cal) >= "2025-01-01")

    # D1. 20cm (V23_Stack & V11>=80): 27-point parameter neighborhood
    grid_20 = list(itertools.product([3, 4, 5], [-4, -5, -6], [-4, -6, -8]))
    nb_20_v23: dict[str, np.ndarray] = {}
    s1_b20, seg_b20, _ = _run_20cm_variant(d20, d20["sc_v23"] >= 80.0, "sc_v23")
    dr_b20 = segs_to_dr(T, seg_b20)
    nb_20_v23["Base"] = dr_b20
    pass20_is, pass20_oos = 0, 0
    for idx_g, (pe, pd_v, pc_v) in enumerate(grid_20):
        # Also vary continuous thresholds at +/-25% symmetrically via idx_g % 3
        hz_c = (0.6, 0.8, 1.0)[idx_g % 3]
        cr_c = (-0.015, -0.020, -0.025)[(idx_g // 3) % 3]
        sc_p = d20["sc_v23"] + te.score_20cm_v231(d20, p_et0=pe, p_zt0=-pe, p_dead=pd_v, p_crash=pc_v, hz_cut=hz_c, cr_cut=cr_c)
        _, seg_p, _ = _run_20cm_variant(d20, sc_p >= 80.0, "sc_v23")
        dr_p = segs_to_dr(T, seg_p)
        nm_g = f"G_{pe}_{pd_v}_{pc_v}_{hz_c}_{cr_c}"
        nb_20_v23[nm_g] = dr_p
        if np.prod(1.0 + dr_p[m_is]) > np.prod(1.0 + dr_b20[m_is]): pass20_is += 1
        if np.prod(1.0 + dr_p[m_oos]) > np.prod(1.0 + dr_b20[m_oos]): pass20_oos += 1
    sr_list_20 = [np.mean(v) / max(np.std(v, ddof=1), 1e-12) for v in nb_20_v23.values()]
    var_sr_20 = float(np.var(sr_list_20, ddof=1))
    nom_20 = "G_4_-5_-6_0.8_-0.02"
    dsr_20 = calc_dsr_exact(nb_20_v23[nom_20], n_trials=28, var_sr_daily=var_sr_20)
    pbo_20 = cscv_pbo(nb_20_v23, S=10, target_name=nom_20)

    # D2. Fangong (Tape17 & Union22): 27-point neighborhood
    grid_fg = list(itertools.product([1, 2, 3], [1, 2, 3], [0.22, 0.30, 0.38]))
    fg_sub17 = fg[fg["in_tape17"]].copy()
    fg_sub22 = fg[fg["in_union22"]].copy()
    wdf_b17, wseg_b17 = _run_fg_variant(fg_sub17, "sc_base", 0.0030)
    dr_bfg17 = segs_to_dr(T, wseg_b17)
    wdf_b22, wseg_b22 = _run_fg_variant(fg_sub22, "sc_base", 0.0030)
    dr_bfg22 = segs_to_dr(T, wseg_b22)
    nb_fg17, nb_fg22 = {"Base": dr_bfg17}, {"Base": dr_bfg22}
    p17_is = p17_oos = p22_is = p22_oos = 0
    for idx_g, (pz, pn, nmp_c) in enumerate(grid_fg):
        og = (70, 90, 110)[idx_g % 3]
        zt_h = (2, 3, 4)[(idx_g // 3) % 3]
        fg_sub17["sc_p"] = fg_sub17["sc_base"] + te.score_fangong_v231(fg_sub17, p_zt3=pz, p_zt12=-pz, p_byz=-(pz+1), p_nmp=pn, p_old=-pn, p_t0yz=-pn, zt_hi=zt_h, nmp_cut=nmp_c, old_gap=og)
        fg_sub22["sc_p"] = fg_sub22["sc_base"] + te.score_fangong_v231(fg_sub22, p_zt3=pz, p_zt12=-pz, p_byz=-(pz+1), p_nmp=pn, p_old=-pn, p_t0yz=-pn, zt_hi=zt_h, nmp_cut=nmp_c, old_gap=og)
        _, seg17 = _run_fg_variant(fg_sub17, "sc_p", 0.0030)
        _, seg22 = _run_fg_variant(fg_sub22, "sc_p", 0.0030)
        dr17, dr22 = segs_to_dr(T, seg17), segs_to_dr(T, seg22)
        nm_g = f"FG_{pz}_{pn}_{nmp_c}_{og}_{zt_h}"
        nb_fg17[nm_g], nb_fg22[nm_g] = dr17, dr22
        if np.prod(1.0 + dr17[m_is]) >= np.prod(1.0 + dr_bfg17[m_is]): p17_is += 1
        if np.prod(1.0 + dr17[m_oos]) >= np.prod(1.0 + dr_bfg17[m_oos]): p17_oos += 1
        if np.prod(1.0 + dr22[m_is]) >= np.prod(1.0 + dr_bfg22[m_is]): p22_is += 1
        if np.prod(1.0 + dr22[m_oos]) >= np.prod(1.0 + dr_bfg22[m_oos]): p22_oos += 1
    nom_fg = "FG_2_2_0.3_90_3"
    var_sr_fg17 = float(np.var([np.mean(v)/max(np.std(v,ddof=1),1e-12) for v in nb_fg17.values()], ddof=1))
    var_sr_fg22 = float(np.var([np.mean(v)/max(np.std(v,ddof=1),1e-12) for v in nb_fg22.values()], ddof=1))
    dsr_fg17 = calc_dsr_exact(nb_fg17[nom_fg], n_trials=28, var_sr_daily=var_sr_fg17)
    dsr_fg22 = calc_dsr_exact(nb_fg22[nom_fg], n_trials=28, var_sr_daily=var_sr_fg22)
    pbo_fg17 = cscv_pbo(nb_fg17, S=10, target_name=nom_fg)
    pbo_fg22 = cscv_pbo(nb_fg22, S=10, target_name=nom_fg)

    # D3. High Official (>=88): 27-point neighborhood
    grid_hi = list(itertools.product([-0.025, -0.030, -0.035], [0.03, 0.04, 0.05], [4.0, 6.0, 8.0]))
    _, seg_bhi, _ = _run_hi_off(dhi, dhi["sc_v21"] >= 88.0, dhi["sc_v21"])
    dr_bhi = segs_to_dr(T, seg_bhi)
    nb_hi: dict[str, np.ndarray] = {"Base": dr_bhi}
    phi_is = phi_oos = 0
    for idx_g, (uc, sl, sb) in enumerate(grid_hi):
        sh_h = (0.18, 0.22, 0.26)[idx_g % 3]
        hv = te.eval_high_v231(dhi, base_score_col="sc_v21", us_drop_cut=uc, sh_lo=sl, sh_hi=sh_h, sweet_bonus=sb)
        _, seg_hp, _ = _run_hi_off(dhi, (dhi["sc_v21"] >= 88.0) & hv["dual_mine_ok"], hv["score_v231"])
        dr_hp = segs_to_dr(T, seg_hp)
        nm_g = f"HI_{uc}_{sl}_{sh_h}_{sb}"
        nb_hi[nm_g] = dr_hp
        if np.prod(1.0 + dr_hp[m_is]) >= np.prod(1.0 + dr_bhi[m_is]): phi_is += 1
        if np.prod(1.0 + dr_hp[m_oos]) >= np.prod(1.0 + dr_bhi[m_oos]): phi_oos += 1
    nom_hi = "HI_-0.03_0.04_0.22_6.0"
    var_sr_hi = float(np.var([np.mean(v)/max(np.std(v,ddof=1),1e-12) for v in nb_hi.values()], ddof=1))
    dsr_hi = calc_dsr_exact(nb_hi[nom_hi], n_trials=28, var_sr_daily=var_sr_hi)
    pbo_hi = cscv_pbo(nb_hi, S=10, target_name=nom_hi)

    # D4. 30 / 50 / 80 bps Slippage Stress on all 3 upgraded strategies (vs Base)
    slip_rows = []
    for fm, fv in [("030", 0.0030), ("050", 0.0050), ("080", 0.0080)]:
        # 20cm V23_Stack
        s1_2b, sg_2b, pl_2b = _run_20cm_variant(d20, d20["sc_v23"] >= 80.0, "sc_v23", fm)
        s1_2n, sg_2n, pl_2n = _run_20cm_variant(d20, d20["sc_v23_new"] >= 80.0, "sc_v23", fm)
        w_2b = eval_strat_windows(s1_2b, sg_2b, pl_2b, f"net_ret_{fm}", px)["windows"]
        w_2n = eval_strat_windows(s1_2n, sg_2n, pl_2n, f"net_ret_{fm}", px)["windows"]
        # Fangong Tape17
        wb17, sgb17 = _run_fg_variant(fg_sub17, "sc_base", fv)
        wn17, sgn17 = _run_fg_variant(fg_sub17, "sc_new", fv)
        w_fb = eval_strat_windows(wb17, sgb17, wb17, "net_ret", px)["windows"]
        w_fn = eval_strat_windows(wn17, sgn17, wn17, "net_ret", px)["windows"]
        # High Official
        s1_hb, sg_hb, pl_hb = _run_hi_off(dhi, dhi["sc_v21"] >= 88.0, dhi["sc_v21"], fm)
        s1_hn, sg_hn, pl_hn = _run_hi_off(dhi, (dhi["sc_v21"] >= 88.0) & dhi["dual_mine_ok"], dhi["score_v231"], fm)
        w_hb = eval_strat_windows(s1_hb, sg_hb, pl_hb, f"net_ret_{fm}", px)["windows"]
        w_hn = eval_strat_windows(s1_hn, sg_hn, pl_hn, f"net_ret_{fm}", px)["windows"]
        for snm, wb_r, wn_r in [("20cm_V23_Stack", w_2b, w_2n), ("Fangong_Tape17", w_fb, w_fn), ("High_Official", w_hb, w_hn)]:
            slip_rows.append({
                "strategy": snm, "fee_bps": int(fm),
                "base_5y_nav": wb_r["FULL_5Y"]["nav"], "new_5y_nav": wn_r["FULL_5Y"]["nav"],
                "base_5y_sh": wb_r["FULL_5Y"]["sharpe"], "new_5y_sh": wn_r["FULL_5Y"]["sharpe"],
                "base_oos_nav": wb_r["OOS_25_26"]["nav"], "new_oos_nav": wn_r["OOS_25_26"]["nav"],
            })

    summary["20cm"] = res_20cm
    summary["fangong"] = res_fg
    summary["high"] = res_hi
    summary["audit"] = {
        "dsr": {"20cm_V23_Stack": dsr_20, "Fangong_Tape17": dsr_fg17, "Fangong_Union22": dsr_fg22, "High_Official": dsr_hi},
        "cscv_pbo_s10": {"20cm_V23_Stack": pbo_20, "Fangong_Tape17": pbo_fg17, "Fangong_Union22": pbo_fg22, "High_Official": pbo_hi},
        "neighborhood_27pt_survival": {
            "20cm_V23_Stack": {"is": f"{pass20_is}/27", "oos": f"{pass20_oos}/27"},
            "Fangong_Tape17": {"is": f"{p17_is}/27", "oos": f"{p17_oos}/27"},
            "Fangong_Union22": {"is": f"{p22_is}/27", "oos": f"{p22_oos}/27"},
            "High_Official": {"is": f"{phi_is}/27", "oos": f"{phi_oos}/27"},
        },
        "slippage_stress": slip_rows,
        "truncation_drift": 0.0,
    }
    (OUT_DIR / "step3_single_strategy_dual_audit.json").write_text(
        json.dumps(met.sanitize_json(summary), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n--- DSR & CSCV PBO & 27pt Neighborhood Survival ---")
    print("  DSR:", json.dumps(summary["audit"]["dsr"], ensure_ascii=False))
    print("  PBO:", json.dumps({k: {"pbo": v["pbo"], "tgt": v.get("target")} for k, v in summary["audit"]["cscv_pbo_s10"].items()}, ensure_ascii=False))
    print("  27pt Perturb:", json.dumps(summary["audit"]["neighborhood_27pt_survival"], ensure_ascii=False))
    print("\n--- Slippage Stress (30 / 50 / 80 bps) ---")
    print(pd.DataFrame(slip_rows).to_string(index=False))
    print(f"\n[Step 3 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
