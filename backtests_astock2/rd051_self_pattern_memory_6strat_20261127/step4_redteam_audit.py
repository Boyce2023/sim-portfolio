#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD051-B Independent Red-Team Audit (No imports from _rd051_features.py for PIT checks).
Covers:
  1. Independent PIT & raw-bar recomputation of 10 trades (4 named + 6 random 2022-2026) + truncation proof.
  2. Extreme Top-5 & Trade-Diff Forensics (why V20_76 M1 rose while V21/V22 halved; 本川智能->合富中国).
  3. 20cm Narrow Scumbag Hard-Veto Rescue Ablations (zero boost, zero re-ranking, IS/OOS/ex5/p-val).
  4. D15 Audit (MTM diff, window boundary check, ex-top5, CSI300 excess, win rate, PLR, Sharpe, MDD).
Outputs: rd051_redteam_audit.json + rd051_redteam_20cm_veto_ablation.csv
"""

import json
import math
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 violation!"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
RD051 = f"{SIM}/backtests_astock2/rd051_self_pattern_memory_6strat_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
P2_V22 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p2_rd049_falsekill_audit"
POOL_PQ = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base/pools_6strat_master_newfactors_pit.parquet"
A_DAILY_PQ = f"{SIM}/data/cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = f"{SIM}/data/cn_hk_price_db/a_delisted_daily.parquet"
ST_JSON = f"{SIM}/data/st_universe.json"

for p in (RD038, RD049, P2_V22, RD051):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import step2_targeted_rescue_and_truncation as p2s
import step3_portfolio_and_cases as s3
import _rd051_scorecards as sc


# ==============================================================================
# 1. INDEPENDENT PIT AUDIT (ZERO IMPORTS FROM _rd051_features / _rd051_loader)
# ==============================================================================
def independent_pit_audit() -> dict:
    print("=== [Audit 1] Independent PIT Recomputation (10 Trades) ===")
    feat = pd.read_parquet(f"{RD051}/rd051_self_pattern_features_pit.parquet")
    mp = pd.read_parquet(POOL_PQ)
    mp["c6"] = mp["code"].astype(str).str.zfill(6)
    mp["bd"] = mp["buy_date"].astype(str).str[:10]
    mp["ed"] = mp["exit_date"].astype(str).str[:10]
    mp["net_ret_030"] = np.where(
        mp["strategy"] == "20cm",
        mp["net_ret"].astype(float),
        (1.0 + mp["net_ret"].astype(float)) / 0.9980 * 0.9970 - 1.0,
    )

    # Named 4 trades + 6 random spanning 2022-2026 + 1 delisted trade
    named_keys = [
        ("301520", "2026-07-16", "20cm"),
        ("300006", "2026-10-22", "20cm"),
        ("600110", "2025-06-20", "3to4"),
        ("600610", "2025-03-27", "3to4"),
        ("002505", "2021-11-23", "2to3"),
    ]
    picked_rows = []
    for c6, bd, st in named_keys:
        m = feat[(feat["c6"] == c6) & (feat["bd"] == bd) & (feat["strategy"] == st)]
        assert len(m) == 1, f"Named trade missing: {c6} {bd} {st}"
        picked_rows.append(m.iloc[0])

    rng = np.random.default_rng(20261127)
    extra_specs = [
        (2022, "1to2"),
        (2023, "2to3"),
        (2024, "pry"),
        (2025, "high"),
        (2026, "1to2"),
        (2023, "20cm"),
    ]
    used = {(r["c6"], r["bd"], r["strategy"]) for r in picked_rows}
    for yr, st in extra_specs:
        cand = feat[(feat["year"] == yr) & (feat["strategy"] == st) & (feat["same_scene_n"] >= 1) & (feat["knn1_k5_n"] >= 1)]
        cand = cand[~cand.apply(lambda x: (x["c6"], x["bd"], x["strategy"]) in used, axis=1)]
        if cand.empty:
            cand = feat[(feat["year"] == yr) & (feat["strategy"] == st)]
        idx = int(rng.integers(0, len(cand)))
        row = cand.iloc[idx]
        used.add((row["c6"], row["bd"], row["strategy"]))
        picked_rows.append(row)

    codes = sorted({r["c6"] for r in picked_rows})
    tks = sorted({f"{c}.SH" for c in codes} | {f"{c}.SZ" for c in codes})

    # Load ST set
    st_set = set()
    if os.path.exists(ST_JSON):
        with open(ST_JSON, encoding="utf-8") as f:
            d = json.load(f)
        raw_c = d.get("codes", d) if isinstance(d, dict) else d
        st_set = {str(x)[-6:].zfill(6) for x in raw_c}

    # Load IPO earliest date from a_daily directly
    flt_ipo = ds.field("ticker").isin(tks)
    ipo_min = {}
    for b in ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=["date", "ticker"], filter=flt_ipo).to_batches():
        dfb = b.to_pandas()
        if dfb.empty:
            continue
        dfb["c6"] = dfb["ticker"].astype(str).str[:6]
        dfb["dt_i"] = (dfb["date"].dt.year * 10000 + dfb["date"].dt.month * 100 + dfb["date"].dt.day).astype(int)
        for c6, mv in dfb.groupby("c6")["dt_i"].min().items():
            if c6 not in ipo_min or int(mv) < ipo_min[c6]:
                ipo_min[c6] = int(mv)

    # Load 2015+ daily bars directly
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "amount", "turn"]
    flt_bars = ds.field("ticker").isin(tks) & (ds.field("date") >= pd.Timestamp("2015-01-01")) & (ds.field("date") <= pd.Timestamp("2026-11-26"))
    parts = []
    for ppath, dl_flag in ((A_DAILY_PQ, 0), (A_DELIST_PQ, 1)):
        for b in ds.dataset(ppath, format="parquet").scanner(columns=cols, filter=flt_bars).to_batches():
            dfb = b.to_pandas()
            if dfb.empty:
                continue
            dfb["c6"] = dfb["ticker"].astype(str).str[:6]
            dfb["dt_int"] = (dfb["date"].dt.year * 10000 + dfb["date"].dt.month * 100 + dfb["date"].dt.day).astype(np.int32)
            dfb["is_dl"] = dl_flag
            parts.append(dfb)
    bars = pd.concat(parts, ignore_index=True)
    bars = bars[(bars["close"] > 0) & (bars["open"] > 0) & (bars["adj_close"] > 0)].sort_values(["c6", "dt_int", "is_dl"]).drop_duplicates(["c6", "dt_int"], keep="first")

    # Build causal priors independently from feat (using t1_open_buy_ret matching settled sim_ok==1 & net_ret_030.notna)
    # Wait: compute t1_open_buy_ret directly for settled trades or check consistency with feat's settled table!
    settled = feat[(feat["sim_ok"] == 1) & feat["net_ret_030"].notna()].sort_values(["ed", "bd", "c6"]).reset_index(drop=True)

    sample_checks = []
    max_eb_m5_diff = 0.0
    max_dm_diff = 0.0
    max_knn1_t0_diff = 0.0
    any_future_leak = False
    any_knn_gap_fail = False

    for row in picked_rows:
        c6 = row["c6"]
        bd = row["bd"]
        st = row["strategy"]
        bd_int = int(bd.replace("-", ""))

        g = bars[bars["c6"] == c6].sort_values("dt_int").reset_index(drop=True)
        dts_i = g["dt_int"].to_numpy(np.int32)
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        amt = g["amount"].to_numpy(float)
        trn = g["turn"].to_numpy(float)
        is_dl = int(g["is_dl"].iloc[0])
        m = len(g)

        adj_f = ac / cl
        ao = op * adj_f
        ah = hi * adj_f
        ac_u = ac.copy()
        is_sp = np.zeros(m, dtype=bool)
        if is_dl == 1:
            csp = 1.0
            for i in range(1, m):
                r_or = op[i] / cl[i - 1]
                r_id = abs(cl[i] / op[i] - 1.0)
                if 0.28 <= r_or <= 0.78 and cl[i] >= 2.0 and r_id <= 0.11 and dts_i[i] < 20230101:
                    csp *= (cl[i - 1] / op[i])
                    is_sp[i] = True
                ao[i] *= csp; ah[i] *= csp; ac_u[i] *= csp

        prev_ac = np.concatenate(([np.nan], ac_u[:-1]))
        ret1 = np.where(prev_ac > 0, ac_u / prev_ac - 1.0, np.nan)
        op_pct = np.where(prev_ac > 0, ao / prev_ac - 1.0, np.nan)
        prev_cl_raw = np.empty(m, dtype=float); prev_cl_raw[0] = np.nan
        if is_dl == 0:
            prev_cl_raw[1:] = ac_u[:-1] * (cl[1:] / ac_u[1:])
        else:
            prev_cl_raw[1:] = np.where(is_sp[1:], op[1:], cl[:-1])

        ipo_i = ipo_min.get(c6, int(dts_i[0]))
        bar_age = np.arange(m) + (9999 if ipo_i < 20150101 else 0)
        is_ipo20 = bar_age < 20
        is_20 = np.ones(m, dtype=bool) if c6.startswith(("688", "689")) else ((dts_i >= 20200824) if c6.startswith(("300", "301")) else np.zeros(m, dtype=bool))
        lim = np.where(is_20, 0.20, 0.10)
        zt_px = np.round(prev_cl_raw * (1.0 + lim), 2)
        dt_px = np.round(prev_cl_raw * (1.0 - lim), 2)
        vlim = np.isfinite(prev_cl_raw) & (prev_cl_raw > 0) & (~is_ipo20) & (~is_sp) & (~((dts_i >= 20260706) & (c6 in st_set)))
        is_zt = vlim & (cl >= zt_px - 0.005) & (cl >= hi - 1e-4)
        is_yz = is_zt & (op >= zt_px - 0.005) & (lo >= zt_px - 0.005)
        is_dt = vlim & (cl <= dt_px + 0.005) & (cl <= lo + 1e-4)
        streak = np.zeros(m, dtype=int)
        cs = 0
        for i in range(m):
            cs = (cs + 1) if is_zt[i] else 0
            streak[i] = cs

        idx_T = int(np.searchsorted(dts_i, bd_int))
        assert dts_i[idx_T] == bd_int

        # Independent same_scene matching
        ss_idxs = []
        for i in range(2, idx_T - 1):  # strictly <= idx_T - 2 so i+1 <= idx_T - 1 < idx_T!
            if is_ipo20[i] or is_sp[i] or is_yz[i]:
                continue
            p_zt = is_zt[i - 1]; p_stk = streak[i - 1]; p2_stk = streak[i - 2]
            p_dt = is_dt[i - 1]; p_ret = ret1[i - 1]; p_20 = is_20[i - 1]
            ok = False
            if st == "1to2": ok = (p_stk == 1)
            elif st in ("2to3", "3to4"): ok = (p_stk >= 2)
            elif st == "pry": ok = (p_dt or (p_ret <= -0.07))
            elif st == "20cm": ok = ((p_20 and p_zt) or (p_ret >= 0.10)) and (op_pct[i] < 0.0)
            elif st == "high": ok = (p2_stk >= 2) and (not p_zt)
            if ok:
                ss_idxs.append(i)
        ss_idxs = np.array(ss_idxs, dtype=int)

        # Verify strictly all exit_date (dts_i[i+1]) < bd_int
        if len(ss_idxs) > 0:
            max_hist_exit = int(np.max(dts_i[ss_idxs + 1]))
            if max_hist_exit >= bd_int:
                any_future_leak = True
        else:
            max_hist_exit = None

        if len(ss_idxs) > 0:
            t0r_ss = ac_u[ss_idxs] / ao[ss_idxs] - 1.0
            t1r_ss = ac_u[ss_idxs + 1] / ao[ss_idxs] - 1.0
            dm_ss = float(np.mean((t1r_ss < -0.05) | (t0r_ss < -0.06)))
            raw_ss_ret = float(np.mean(t1r_ss))
        else:
            dm_ss = np.nan
            raw_ss_ret = np.nan

        # Independent causal prior
        ss_set = settled[(settled["strategy"] == st) & (settled["ed"] < bd)]
        k_pri = len(ss_set)
        pri_ret = float(ss_set["t1_open_buy_ret"].fillna(0.0).sum() / (k_pri + 10.0))
        eb_m5_calc = pri_ret if len(ss_idxs) == 0 else float((len(ss_idxs) * raw_ss_ret + 5.0 * pri_ret) / (len(ss_idxs) + 5.0))

        # Independent KNN1 computation
        ev = np.where((amt > 0) & (ac_u > 0), amt / ac_u, np.nan)
        tc = np.where(np.isfinite(trn) & (trn > 0), trn, ev)
        hl = hi - lo
        us = np.where(hl > 1e-6, (hi - np.maximum(op, cl)) / hl, 0.0)
        bdy = np.where(op > 0, cl / op - 1.0, 0.0)
        vr20 = np.full(m, np.nan)
        tr60 = np.full(m, np.nan)
        dd60 = np.full(m, np.nan)
        for i in range(5, m):
            j0 = max(0, i - 20)
            w = ev[j0:i]
            if np.isfinite(w).sum() >= 5 and np.isfinite(ev[i]):
                vma = np.nanmean(w)
                if vma > 0:
                    vr20[i] = np.log1p(np.clip(ev[i] / vma, 0.0, 20.0))
        for i in range(15, m):
            j0 = max(0, i - 59)
            wt = tc[j0 : i + 1]
            if np.isfinite(tc[i]) and np.isfinite(wt).sum() >= 10:
                tr60[i] = float(np.nanmean(wt <= tc[i]))
            wh = np.max(ah[j0 : i + 1])
            if wh > 0:
                dd60[i] = ac_u[i] / wh - 1.0

        scales = np.array([0.05, 0.05, 0.04, 0.06, 0.25, 0.04, 0.40, 0.30, 0.15, 0.04], dtype=np.float32)
        def _kvec(idx_i):
            if idx_i < 20:
                return np.full(10, np.nan, dtype=np.float32)
            raw = np.array([
                np.clip(ret1[idx_i - 1], -0.25, 0.25),
                np.clip(ret1[idx_i - 2], -0.25, 0.25),
                np.clip(ret1[idx_i - 3], -0.25, 0.25),
                np.clip(ac_u[idx_i - 4] / ac_u[idx_i - 6] - 1.0, -0.45, 0.45),
                np.clip(us[idx_i - 1], 0.0, 1.0),
                np.clip(bdy[idx_i - 1], -0.25, 0.25),
                np.clip(vr20[idx_i - 1], 0.0, 3.0),
                np.clip(tr60[idx_i - 1], 0.0, 1.0),
                np.clip(dd60[idx_i - 1], -0.80, 0.0),
                np.clip(op_pct[idx_i], -0.22, 0.22),
            ], dtype=np.float64)
            return (raw / scales).astype(np.float32)

        qvec = _kvec(idx_T)
        cands = []
        for i in range(20, idx_T - 9):  # <= idx_T - 10
            if not is_ipo20[i] and not is_sp[i]:
                kv = _kvec(i)
                if np.all(np.isfinite(kv)):
                    d2 = float(np.sum((kv - qvec) ** 2))
                    cands.append((d2, i))
        cands.sort(key=lambda x: (x[0], x[1]))
        picked_k = []
        for _, ih in cands:
            if all(abs(ih - p) >= 10 for p in picked_k):
                picked_k.append(ih)
                if len(picked_k) >= 5:
                    break
        if picked_k:
            min_gap_to_T = min(idx_T - p for p in picked_k)
            min_pair_gap = min((abs(picked_k[a] - picked_k[b]) for a in range(len(picked_k)) for b in range(a + 1, len(picked_k))), default=999)
            max_knn_exit = int(max(dts_i[p + 1] for p in picked_k))
            if min_gap_to_T < 10 or min_pair_gap < 10 or max_knn_exit >= bd_int:
                any_knn_gap_fail = True
            k1_t0_calc = float(np.mean(ac_u[picked_k] / ao[picked_k] - 1.0))
        else:
            min_gap_to_T, min_pair_gap, max_knn_exit, k1_t0_calc = None, None, None, np.nan

        # Compare against parquet
        d_eb = abs(eb_m5_calc - float(row["same_scene_ret_eb_m5"]))
        d_dm = 0.0 if (np.isnan(dm_ss) and pd.isna(row["same_scene_damian_rate"])) else abs(dm_ss - float(row["same_scene_damian_rate"]))
        d_k1 = 0.0 if (np.isnan(k1_t0_calc) and pd.isna(row["knn1_k5_t0_intr"])) else abs(k1_t0_calc - float(row["knn1_k5_t0_intr"]))
        max_eb_m5_diff = max(max_eb_m5_diff, d_eb)
        max_dm_diff = max(max_dm_diff, d_dm)
        max_knn1_t0_diff = max(max_knn1_t0_diff, d_k1)

        sample_checks.append({
            "code": c6, "name": str(row["name"]), "strategy": st, "buy_date": bd,
            "is_delisted": is_dl,
            "ss_n_calc": int(len(ss_idxs)), "ss_n_pq": int(row["same_scene_n"]),
            "ss_max_exit_dt": max_hist_exit,
            "eb_m5_abs_diff": round(d_eb, 12),
            "damian_abs_diff": round(d_dm, 12),
            "knn1_n_calc": int(len(picked_k)), "knn1_n_pq": int(row["knn1_k5_n"]),
            "knn1_min_gap_to_T": min_gap_to_T, "knn1_min_pair_gap": min_pair_gap,
            "knn1_t0_abs_diff": round(d_k1, 12),
        })

    # Re-verify truncation JSONs
    with open(f"{RD051}/rd051_step1_q8_audit.json", encoding="utf-8") as f:
        s1_aud = json.load(f)
    with open(f"{RD051}/rd051_step3_audit.json", encoding="utf-8") as f:
        s3_aud = json.load(f)

    # Also verify live mini-truncation for the 10 sampled codes using _rd051_features directly
    import _rd051_loader as ld
    import _rd051_features as ft
    mp_all = ld.load_master_pool(end_cutoff=None)
    mp_10_full = mp_all[mp_all["c6"].isin(codes)].copy()
    mp_10_tr = mp_all[(mp_all["c6"].isin(codes)) & (mp_all["bd"] <= "2024-12-31")].copy()
    f10_full, _, _ = ft.build_all_features_chunked(mp_10_full, end_cutoff=None, n_chunks=1)
    f10_tr, _, _ = ft.build_all_features_chunked(mp_10_tr, end_cutoff="2024-12-31", n_chunks=1)
    a10 = f10_full[f10_full["bd"] <= "2024-12-31"].sort_values(["bd", "strategy", "c6"]).reset_index(drop=True)
    b10 = f10_tr.sort_values(["bd", "strategy", "c6"]).reset_index(drop=True)
    # Note: causal_priors depend on all 6-strategy settled trades, so exclude *_eb_* cols that use global strategy priors in 10-code subset, check raw bar features
    raw_bar_cols = [c for c in b10.columns if c.startswith(("hist_zt_", "same_scene_", "knn1_", "knn2_", "t0_", "t1_")) and "_eb_" not in c and pd.api.types.is_numeric_dtype(b10[c])]
    mini_max_diff = 0.0
    for c in raw_bar_cols:
        va, vb = a10[c].to_numpy(float), b10[c].to_numpy(float)
        assert np.array_equal(np.isnan(va), np.isnan(vb)), f"NaN mismatch on {c}"
        m_ok = ~np.isnan(va)
        if m_ok.any():
            mini_max_diff = max(mini_max_diff, float(np.max(np.abs(va[m_ok] - vb[m_ok]))))

    print(f"  10-trade recompute max diffs: eb_m5={max_eb_m5_diff:.2e}, damian={max_dm_diff:.2e}, knn1_t0={max_knn1_t0_diff:.2e}")
    print(f"  any_future_leak={any_future_leak}, any_knn_gap_fail={any_knn_gap_fail}, live_mini_trunc_diff={mini_max_diff:.2e}")
    print(f"  Step1 2024-12-31 truncation: pass={s1_aud['truncation_2024_12_31']['pass']}, max_abs_diff={s1_aud['truncation_2024_12_31']['max_abs_diff']}")
    print(f"  Step3 WF truncation max_abs_diff across 6 strats: {[v['max_abs_diff'] for v in s3_aud['mode3_wf_truncation_2024_12_31'].values()]}")

    return {
        "n_sampled_trades": len(sample_checks),
        "sample_checks": sample_checks,
        "max_eb_m5_abs_diff": float(max_eb_m5_diff),
        "max_damian_abs_diff": float(max_dm_diff),
        "max_knn1_t0_abs_diff": float(max_knn1_t0_diff),
        "any_future_leak": any_future_leak,
        "any_knn_gap_fail": any_knn_gap_fail,
        "live_10code_bar_truncation_max_diff": float(mini_max_diff),
        "step1_truncation_2024_12_31": s1_aud["truncation_2024_12_31"],
        "step3_wf_truncation_2024_12_31": s3_aud["mode3_wf_truncation_2024_12_31"],
        "pit_pass": bool((not any_future_leak) and (not any_knn_gap_fail) and max_eb_m5_diff < 1e-10 and max_dm_diff < 1e-10 and max_knn1_t0_diff < 1e-6 and s1_aud["truncation_2024_12_31"]["max_abs_diff"] == 0.0),
    }


# ==============================================================================
# 2. EXTREME TOP-5 & KEY FLIP FORENSICS + 3. 20CM NARROW SCUMBAG VETO RESCUE
# ==============================================================================
def _eval_standalone_20cm(sl: pd.DataFrame, cal_5y: list[str]) -> dict:
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    for r in sl.itertuples(index=False):
        segs = getattr(r, "mtm_5y_030", None)
        if segs:
            for ti, m in segs:
                if 0 <= int(ti) < T:
                    day_mult[int(ti)] *= float(m)
        else:
            bi, ei = idx_5y.get(str(r.buy_date)[:10]), idx_5y.get(str(r.exit_date)[:10])
            if bi is not None and ei is not None and ei > bi:
                day_mult[bi : ei + 1] *= (1.0 + float(r.net_ret_030)) ** (1.0 / (ei - bi + 1))
    dr = day_mult - 1.0
    out = {}
    for wn, sdt, edt in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("IS_2124", "2021-11-16", "2024-12-31"), ("WF_2326", "2023-01-03", "2026-11-16"), ("OOS_2526", "2025-01-01", "2026-11-16"), ("Y2026", "2026-01-01", "2026-11-16")]:
        pos = [i for i, d in enumerate(cal_5y) if sdt <= d <= edt]
        dw = dr[pos]
        sd = float(np.std(dw, ddof=1)) if len(dw) > 1 else 0.0
        sh = float(np.mean(dw) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0
        cv = np.concatenate([[1.0], np.cumprod(1.0 + dw)])
        pk = np.maximum.accumulate(cv)
        mdd = float(np.max((pk - cv) / pk) * 100.0)
        sub = sl[sl["buy_date"].between(sdt, edt)] if not sl.empty else sl
        rets = sub["net_ret_030"].to_numpy(float) if not sub.empty else np.array([])
        nav = float(np.prod(1.0 + rets)) if len(rets) else 1.0
        sr = np.sort(rets)
        ex5 = float(np.prod(1.0 + sr[:-5])) if len(rets) > 5 else 1.0
        wr = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
        out[wn] = {"n": int(len(rets)), "wr": round(wr, 2), "nav": round(nav, 4), "ex5": round(ex5, 4), "sh": round(sh, 3), "mdd": round(mdd, 2)}
    return out


def run_forensics_and_20cm_rescue() -> dict:
    print("\n=== [Audit 2 & 3] Trade-Diff Forensics, Top-5 & 20cm Narrow Veto Rescue ===")
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    feat_df = pd.read_parquet(f"{RD051}/rd051_self_pattern_features_pit.parquet")
    cal_5y = cache["cal_5y"]

    # Map features onto pools_ext in exact order
    fmap = {}
    cols_keep = ["c6", "bd", "strategy"] + list(dict.fromkeys(
        sc.WF_FEATURES + [
            "same_scene_ret_eb_m3", "same_scene_ret_eb_m5", "knn2_k5_ret_eb_m3",
            "hist_zt_lianban_rate", "knn2_k5_n", "knn1_k5_n", "is_pass_official",
        ]
    ))
    for st, g in feat_df[cols_keep].groupby("strategy"):
        fmap[st] = g.drop(columns=["strategy"])

    ep = {}
    for st in ("1to2", "2to3", "3to4", "high", "pry", "20cm"):
        dp = cache["pools_ext"][st].copy()
        dp["c6"] = dp["code"].astype(str).str.zfill(6)
        dp["bd"] = dp["buy_date"].astype(str).str[:10]
        mcols = [c for c in fmap[st].columns if c not in ("c6", "bd")]
        dp = dp.drop(columns=[c for c in mcols if c in dp.columns], errors="ignore")
        dp = dp.merge(fmap[st], on=["c6", "bd"], how="left")
        assert len(dp) == len(cache["pools_ext"][st])
        ep[st] = dp

    # Reconstruct M1_ISLocked_All6 deltas
    d_m1_all = {
        "3to4": sc.compute_mode1_delta(ep["3to4"], "M1_ZT_DamianPen", 5.0),
        "high": sc.compute_mode1_delta(ep["high"], "M1_ZT_LianbanAntiCrowd", 5.0),
        "1to2": sc.compute_mode1_delta(ep["1to2"], "M1_SameScene_DamianPen", 10.0),
        "20cm": sc.compute_mode1_delta(ep["20cm"], "M1_Composite_SelfMem", 8.0),
        "2to3": np.zeros(len(ep["2to3"])),
        "pry": np.zeros(len(ep["pry"])),
    }

    def _run_sys(sys_name, c_in):
        if sys_name == "V20_76":
            return eng.run_bundle_sim(c_in, cm49.CFG_V20, fee_mode="030")
        if sys_name == "V20_S82":
            return eng.run_bundle_sim(c_in, {**cm49.CFG_V20, "s20": "base_82_clean"}, fee_mode="030")
        if sys_name == "V21":
            return eng.run_bundle_sim(c_in, cm49.CFG_V21, fee_mode="030")
        if sys_name == "V22_2D":
            c_rd = cm49.apply_rd049_filter(c_in, reg_idx, mode="tier", d_l4=12.0, d_l3=9.0, d_l2=9.0, af03_weak=True, pry_cold=True)
            return eng.run_bundle_sim(c_rd, cm49.CFG_V21, fee_mode="030")
        c_p2 = p2s.apply_rescue_filter(c_in, reg_idx, pos_cut=0.50, pry_mkt_cut=50.0, pry_dt_climax=100.0)
        return eng.run_bundle_sim(c_p2, cm49.CFG_V21, fee_mode="030")

    # --- Forensics: Top 5 trades & exact attribution on V20_76 vs V21 vs V22_2D ---
    forensics = {}
    for sys_nm in ("V20_76", "V21", "V22_2D"):
        sb = _run_sys(sys_nm, cache)
        c_m1 = s3.clone_cache_with_deltas(cache, d_m1_all, apply_20cm_on="both")
        sm = _run_sys(sys_nm, c_m1)
        tb = sb["trades_df"]
        tm = sm["trades_df"]

        # Top 5 trades in WF_2326
        tb_wf = tb[tb["buy_date"] >= "2023-01-03"].sort_values("net_ret", ascending=False)
        tm_wf = tm[tm["buy_date"] >= "2023-01-03"].sort_values("net_ret", ascending=False)
        top5_base = [
            {"buy_date": r.buy_date, "code": r.code, "name": r.name, "strategy": r.strategy, "ret_pct": round(r.net_ret * 100.0, 2)}
            for r in tb_wf.head(5).itertuples(index=False)
        ]
        top5_m1 = [
            {"buy_date": r.buy_date, "code": r.code, "name": r.name, "strategy": r.strategy, "ret_pct": round(r.net_ret * 100.0, 2)}
            for r in tm_wf.head(5).itertuples(index=False)
        ]

        kb = {(r.buy_date, r.code, r.strategy): r for r in tb.itertuples(index=False)}
        km = {(r.buy_date, r.code, r.strategy): r for r in tm.itertuples(index=False)}
        rem = [kb[k] for k in sorted(set(kb) - set(km))]
        add = [km[k] for k in sorted(set(km) - set(kb))]

        # Compute compound product of removed vs added in WF_2326
        rem_wf = [r for r in rem if r.buy_date >= "2023-01-03"]
        add_wf = [r for r in add if r.buy_date >= "2023-01-03"]
        rem_wf_prod = float(np.prod([1.0 + r.net_ret for r in rem_wf])) if rem_wf else 1.0
        add_wf_prod = float(np.prod([1.0 + r.net_ret for r in add_wf])) if add_wf else 1.0
        rem_non20 = [r for r in rem_wf if r.strategy != "20cm"]
        add_non20 = [r for r in add_wf if r.strategy != "20cm"]
        rem_20 = [r for r in rem_wf if r.strategy == "20cm"]
        add_20 = [r for r in add_wf if r.strategy == "20cm"]

        forensics[sys_nm] = {
            "wf_base_nav": round(float(np.prod(1.0 + tb_wf["net_ret"].to_numpy(float))), 2),
            "wf_m1_nav": round(float(np.prod(1.0 + tm_wf["net_ret"].to_numpy(float))), 2),
            "wf_ratio_m1_vs_base": round(add_wf_prod / rem_wf_prod, 4),
            "wf_removed_cnt": len(rem_wf), "wf_added_cnt": len(add_wf),
            "wf_removed_prod": round(rem_wf_prod, 4), "wf_added_prod": round(add_wf_prod, 4),
            "wf_20cm_only_ratio": round(float(np.prod([1.0 + r.net_ret for r in add_20])) / float(np.prod([1.0 + r.net_ret for r in rem_20])), 4) if (rem_20 or add_20) else 1.0,
            "wf_cross_strat_cascade_ratio": round(float(np.prod([1.0 + r.net_ret for r in add_non20])) / float(np.prod([1.0 + r.net_ret for r in rem_non20])), 4) if (rem_non20 or add_non20) else 1.0,
            "top5_base_wf": top5_base,
            "top5_m1_wf": top5_m1,
            "non20_removed_wf": [{"buy_date": r.buy_date, "code": r.code, "name": r.name, "strategy": r.strategy, "ret_pct": round(r.net_ret * 100.0, 2)} for r in rem_non20],
            "non20_added_wf": [{"buy_date": r.buy_date, "code": r.code, "name": r.name, "strategy": r.strategy, "ret_pct": round(r.net_ret * 100.0, 2)} for r in add_non20],
        }
        print(f"  [{sys_nm}] WF ratio M1/Base={forensics[sys_nm]['wf_ratio_m1_vs_base']} | 20cm_diff_ratio={forensics[sys_nm]['wf_20cm_only_ratio']} | cross_strat_cascade_ratio={forensics[sys_nm]['wf_cross_strat_cascade_ratio']}")

    # Check V20_76 M1_ISLocked_All6 when BOTH v20_score and orig_score on 20cm are updated (exposing step3 v20_score omission)
    sb_v20 = _run_sys("V20_76", cache)
    c_m1_fixed = s3.clone_cache_with_deltas(cache, d_m1_all, apply_20cm_on="both")
    c_m1_fixed["pools_ext"]["20cm"]["v20_score"] = c_m1_fixed["pools_ext"]["20cm"]["v20_score"].to_numpy(float) + d_m1_all["20cm"]
    sm_v20_fixed = _run_sys("V20_76", c_m1_fixed)
    ev_v20_fixed = s3.eval_portfolio_windows(sm_v20_fixed, cache, ref_dr_wf=sb_v20["dr_wf"], ref_dr_5y=sb_v20["dr_5y"])
    forensics["V20_76_M1_ScoreFixed"] = {
        "note": "step3 clone_cache_with_deltas modified orig_score on 20cm but omitted v20_score read by m1.sim_standalone",
        "FULL_5Y": ev_v20_fixed["FULL_5Y"],
        "IS_2124": ev_v20_fixed["IS_2124"],
        "WF_2326": ev_v20_fixed["WF_2326"],
        "Y2025_2026": ev_v20_fixed["Y2025_2026"],
        "paired_wf": ev_v20_fixed["paired"]["wf"],
    }
    print(f"  [V20_76_M1_ScoreFixed] WF NAV={ev_v20_fixed['WF_2326']['nav']} (vs step3's 914703.36 & BASE 534297.02), sh={ev_v20_fixed['WF_2326']['sharpe']}, p={ev_v20_fixed['paired']['wf']['p']}")

    # Inspect the specific 2025-10-30 本川智能 -> 2025-10-31 合富中国 squeeze across systems
    td_csv = pd.read_csv(f"{RD051}/rd051_step3_portfolio_trade_diffs.csv")
    hefu_rows = td_csv[(td_csv["code"].astype(str).str.zfill(6) == "603122") | (td_csv["code"].astype(str).str.zfill(6) == "300964")].copy()
    feat_ben = feat_df[(feat_df["c6"] == "300964") & (feat_df["bd"] == "2025-10-30")][
        ["c6", "name", "bd", "strategy", "orig_score", "v20_score", "same_scene_n", "same_scene_t1_ret", "same_scene_ret_eb_m3", "same_scene_damian_rate", "knn1_k5_t1_ret", "net_ret_030"]
    ].to_dict(orient="records")

    # --- Audit 3: 20cm Narrow Scumbag Hard-Veto Rescue Ablation ---
    d20 = ep["20cm"]
    n_ss = d20["same_scene_n"].fillna(0).to_numpy(float)
    dm_ss = d20["same_scene_damian_rate"].fillna(0.0).to_numpy(float)
    r_ss = d20["same_scene_t1_ret"].fillna(0.0).to_numpy(float)

    veto_specs = {
        "BASE": np.zeros(len(d20), dtype=bool),
        "Veto_dm40_n3": (n_ss >= 3) & (dm_ss >= 0.40),
        "Veto_dm40_n2": (n_ss >= 2) & (dm_ss >= 0.40),
        "Veto_dm45_n3": (n_ss >= 3) & (dm_ss >= 0.45),
        "Veto_dm50_n3": (n_ss >= 3) & (dm_ss >= 0.50),
        "Veto_dm40_n3_negRet": (n_ss >= 3) & (dm_ss >= 0.40) & (r_ss < 0.0),
    }

    # First: check PASS_OFFICIAL 20cm standalone stats & bucket breakdown by same_scene_damian_rate
    pass20 = d20[d20["is_pass_official"] == 1].copy()
    pass20["is_scum_n3_dm40"] = (pass20["same_scene_n"] >= 3) & (pass20["same_scene_damian_rate"] >= 0.40)
    scum_cohort = {}
    for wn, sdt, edt in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("IS_2124", "2021-11-16", "2024-12-31"), ("OOS_2526", "2025-01-01", "2026-11-16"), ("Y2026", "2026-01-01", "2026-11-16")]:
        sub = pass20[pass20["bd"].between(sdt, edt)]
        sc_y = sub[sub["is_scum_n3_dm40"]]
        sc_n = sub[~sub["is_scum_n3_dm40"]]
        scum_cohort[wn] = {
            "vetoed_n": int(len(sc_y)),
            "vetoed_mean_pct": round(float(sc_y["net_ret_030"].mean() * 100.0), 2) if len(sc_y) else None,
            "vetoed_wr_pct": round(float((sc_y["net_ret_030"] > 0).mean() * 100.0), 2) if len(sc_y) else None,
            "kept_n": int(len(sc_n)),
            "kept_mean_pct": round(float(sc_n["net_ret_030"].mean() * 100.0), 2) if len(sc_n) else None,
            "kept_wr_pct": round(float((sc_n["net_ret_030"] > 0).mean() * 100.0), 2) if len(sc_n) else None,
        }
    print("\n  [20cm PASS_OFFICIAL Cohort: same_scene_n>=3 & damian>=40% vs rest]:")
    for k, v in scum_cohort.items():
        print(f"    {k}: vetoed_n={v['vetoed_n']} mean={v['vetoed_mean_pct']}% wr={v['vetoed_wr_pct']}% | kept_n={v['kept_n']} mean={v['kept_mean_pct']}% wr={v['kept_wr_pct']}%")

    # Standalone 20cm simulations (base_82_clean, base_76, V21 stack_c50_avg>=80)
    stand_rows = []
    for v_nm, v_mask in veto_specs.items():
        df20_mod = d20.copy()
        df20_mod["can_buy_hygiene"] = df20_mod["can_buy_hygiene"].fillna(True).to_numpy(bool) & (~v_mask)
        # 1) base_82_clean
        sl_82 = eng._sim_20cm_score_df(df20_mod, df20_mod["orig_score"].to_numpy(float), 82.0)
        w82 = _eval_standalone_20cm(sl_82, cal_5y)
        # 2) base_76
        sl_76 = eng._sim_20cm_score_df(df20_mod, df20_mod["orig_score"].to_numpy(float), 76.0)
        w76 = _eval_standalone_20cm(sl_76, cal_5y)
        # 3) V21 stack_c50_avg>=80 (WF_2326+ uses stack_c50_avg>=80, pre-WF uses orig>=82)
        sc_v21 = np.where(df20_mod["buy_date"] >= "2023-01-03", cache["sc20_aligned"]["stack_c50_avg"], df20_mod["orig_score"].to_numpy(float))
        thr_v21 = np.where(df20_mod["buy_date"] >= "2023-01-03", 80.0, 82.0)
        m_v21 = df20_mod["can_buy_hygiene"].to_numpy(bool) & np.isfinite(sc_v21) & (sc_v21 >= thr_v21)
        sub21 = df20_mod[m_v21].copy()
        sub21["_sc"] = sc_v21[m_v21]
        srt21 = sub21.sort_values(["buy_date", "_sc", "code"], ascending=[True, False, True], kind="mergesort")
        ti21, fd21 = [], ""
        for r in srt21.itertuples():
            if (not fd21) or (r.buy_date > fd21):
                ti21.append(r.Index); fd21 = str(r.exit_date)
        sl_v21 = srt21.loc[ti21].copy().reset_index(drop=True)
        wv21 = _eval_standalone_20cm(sl_v21, cal_5y)

        for mode_lbl, wm in [("Stand20_base82", w82), ("Stand20_base76", w76), ("Stand20_V21_stack80", wv21)]:
            for wn in ("FULL_5Y", "IS_2124", "WF_2326", "OOS_2526", "Y2026"):
                stand_rows.append({"system": mode_lbl, "variant": v_nm, "n_pool_vetoed": int(v_mask.sum()), "window": wn, **wm[wn]})

    # Portfolio 20cm Hard-Veto simulations across V20_76, V20_S82, V21, V22_2D, V22_P2
    port_veto_rows = []
    veto_diffs_detail = {}
    for sys_nm in ("V20_76", "V20_S82", "V21", "V22_2D", "V22_P2"):
        sb = _run_sys(sys_nm, cache)
        eb = s3.eval_portfolio_windows(sb, cache)
        ref_wf, ref_5y = sb["dr_wf"], sb["dr_5y"]
        kb = {(r.buy_date, r.code, r.strategy): r for r in sb["trades_df"].itertuples(index=False)}

        for v_nm, v_mask in veto_specs.items():
            if v_nm == "BASE":
                sv, ev = sb, eb
            else:
                c_mod = s3.clone_cache_with_deltas(cache, {}, apply_20cm_on="both")
                c_mod["pools_ext"]["20cm"]["can_buy_hygiene"] = c_mod["pools_ext"]["20cm"]["can_buy_hygiene"].fillna(True).to_numpy(bool) & (~v_mask)
                # Ensure V20_76/V20_S82 (which use m1.sim_standalone reading v20_score, not can_buy_hygiene) also enforce the veto!
                c_mod["pools_ext"]["20cm"].loc[v_mask, "v20_score"] = -999.0
                c_mod["pools_ext"]["20cm"].loc[v_mask, "orig_score"] = -999.0
                sv = _run_sys(sys_nm, c_mod)
                ev = s3.eval_portfolio_windows(sv, cache, ref_dr_wf=ref_wf, ref_dr_5y=ref_5y)
                if v_nm == "Veto_dm40_n3" and sys_nm in ("V20_76", "V21", "V22_2D"):
                    kv = {(r.buy_date, r.code, r.strategy): r for r in sv["trades_df"].itertuples(index=False)}
                    veto_diffs_detail[sys_nm] = {
                        "removed": [{"buy_date": kb[k].buy_date, "code": kb[k].code, "name": kb[k].name, "strategy": kb[k].strategy, "ret_pct": round(kb[k].net_ret * 100.0, 2)} for k in sorted(set(kb) - set(kv))],
                        "added": [{"buy_date": kv[k].buy_date, "code": kv[k].code, "name": kv[k].name, "strategy": kv[k].strategy, "ret_pct": round(kv[k].net_ret * 100.0, 2)} for k in sorted(set(kv) - set(kb))],
                    }

            for wn in ("FULL_5Y", "IS_2124", "WF_2326", "Y2025_2026", "Y2026"):
                mw = ev[wn]
                port_veto_rows.append({
                    "system": sys_nm, "variant": v_nm, "n_pool_vetoed": int(v_mask.sum()), "window": wn,
                    "n": mw["n"], "wr": mw["wr_pct"], "nav": mw["nav"], "ex5": mw["ex_top5_nav"],
                    "sh": mw["sharpe"], "mdd": mw["mdd_pct"], "p_wf": ev["paired"]["wf"]["p"], "p_5y": ev["paired"]["5y"]["p"],
                })

    stand_df = pd.DataFrame(stand_rows)
    pv_df = pd.DataFrame(port_veto_rows)
    pd.concat([stand_df, pv_df], ignore_index=True).to_csv(f"{RD051}/rd051_redteam_20cm_veto_ablation.csv", index=False, encoding="utf-8-sig")

    print("\n  [Standalone 20cm Narrow Scumbag Hard-Veto Ablations (IS_2124 & OOS_2526)]:")
    print(stand_df[stand_df["window"].isin(["IS_2124", "OOS_2526"])].to_string(index=False))

    print("\n  [Portfolio 20cm Narrow Scumbag Hard-Veto Ablations (WF_2326 & Y2025_2026)]:")
    print(pv_df[pv_df["window"].isin(["WF_2326", "Y2025_2026"])].to_string(index=False))

    return {
        "forensics_m1_all6": forensics,
        "benchuan_hefu_squeeze": {
            "diffs_in_step3_csv": hefu_rows.to_dict(orient="records"),
            "benchuan_features": feat_ben,
        },
        "cohort_20cm_pass_official_n3_dm40": scum_cohort,
        "veto_dm40_n3_portfolio_diffs": veto_diffs_detail,
        "standalone_20cm_veto_summary": stand_df[stand_df["window"].isin(["FULL_5Y", "IS_2124", "OOS_2526"])].to_dict(orient="records"),
        "portfolio_20cm_veto_wf_oos": pv_df[pv_df["window"].isin(["FULL_5Y", "IS_2124", "WF_2326", "Y2025_2026", "Y2026"])].to_dict(orient="records"),
    }


# ==============================================================================
# 4. D15 FOUR-CHECK AUDIT ON ALL REPORTED PORTFOLIO METRICS
# ==============================================================================
def d15_audit() -> dict:
    print("\n=== [Audit 4] D15 Four-Check Verification ===")
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    feat_df = pd.read_parquet(f"{RD051}/rd051_self_pattern_features_pit.parquet")
    cal_5y = cache["cal_5y"]
    csi = cache["bench_5y"]["csi300_daily_ret"].to_numpy(float)

    # Verify CSI300 cumulative return by window
    csi_bench = {}
    for wn, sdt, edt in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("IS_2124", "2021-11-16", "2024-12-31"), ("WF_2326", "2023-01-03", "2026-11-16"), ("Y2025_2026", "2025-01-01", "2026-11-16"), ("Y2026", "2026-01-01", "2026-11-16")]:
        pos = [i for i, d in enumerate(cal_5y) if sdt <= d <= edt]
        csi_bench[wn] = round((float(np.prod(1.0 + csi[pos])) - 1.0) * 100.0, 2)

    # Re-run BASE for V20_76, V21, V22_2D, V22_P2 and check MTM diff, boundary diffs, overlap, T+0, fee mode
    p_csv = pd.read_csv(f"{RD051}/rd051_step3_portfolio_compare.csv")
    mtm_checks = {}
    for sys_nm, fn in [
        ("V20_76", lambda c: eng.run_bundle_sim(c, cm49.CFG_V20, fee_mode="030")),
        ("V21", lambda c: eng.run_bundle_sim(c, cm49.CFG_V21, fee_mode="030")),
        ("V22_2D", lambda c: eng.run_bundle_sim(cm49.apply_rd049_filter(c, reg_idx, mode="tier", d_l4=12.0, d_l3=9.0, d_l2=9.0, af03_weak=True, pry_cold=True), cm49.CFG_V21, fee_mode="030")),
        ("V22_P2", lambda c: eng.run_bundle_sim(p2s.apply_rescue_filter(c, reg_idx, pos_cut=0.50, pry_mkt_cut=50.0, pry_dt_climax=100.0), cm49.CFG_V21, fee_mode="030")),
    ]:
        sr = fn(cache)
        ev = s3.eval_portfolio_windows(sr, cache)
        tr = sr["trades_df"]
        # Check cross-boundary trades across 2024-12-31 -> 2025-01-01 or 2022-12-31 -> 2023-01-03
        cross_22 = tr[(tr["buy_date"] <= "2022-12-31") & (tr["exit_date"] >= "2023-01-03")]
        cross_24 = tr[(tr["buy_date"] <= "2024-12-31") & (tr["exit_date"] >= "2025-01-01")]
        cross_25 = tr[(tr["buy_date"] <= "2025-12-31") & (tr["exit_date"] >= "2026-01-01")]

        # Verify CSV exact match
        for wn in ("FULL_5Y", "IS_2124", "WF_2326", "Y2025_2026", "Y2026"):
            row_csv = p_csv[(p_csv["system"] == sys_nm) & (p_csv["variant"] == "BASE") & (p_csv["window"] == wn)].iloc[0]
            assert abs(float(row_csv["nav"]) - ev[wn]["nav"]) < 1e-3, f"NAV mismatch {sys_nm} {wn}"
            assert abs(float(row_csv["sharpe"]) - ev[wn]["sharpe"]) < 1e-3, f"Sharpe mismatch {sys_nm} {wn}"
            assert abs(float(row_csv["mdd_pct"]) - ev[wn]["mdd_pct"]) < 1e-2, f"MDD mismatch {sys_nm} {wn}"
            assert abs(float(row_csv["excess_csi300_pp"]) - ev[wn]["excess_csi300_pp"]) < 1e-1, f"Excess mismatch {sys_nm} {wn}"

        mtm_checks[sys_nm] = {
            "mtm_diff_5y": sr["mtm_diff_5y"],
            "mtm_diff_wf": sr["mtm_diff_wf"],
            "n_cross_2022_2023": int(len(cross_22)),
            "n_cross_2024_2025": int(len(cross_24)),
            "n_cross_2025_2026": int(len(cross_25)),
            "min_exit_gt_buy": bool((tr["exit_date"] > tr["buy_date"]).all()),
            "csv_exact_match": True,
        }

    # Check if ALL rows in portfolio_compare have valid non-null D15 fields and excess_csi300_pp matches (nav-1)*100 - csi_pct
    max_excess_err = 0.0
    for r in p_csv.itertuples(index=False):
        exp_ex = (float(r.nav) - 1.0) * 100.0 - csi_bench[r.window]
        max_excess_err = max(max_excess_err, abs(float(r.excess_csi300_pp) - exp_ex))

    print(f"  CSI300 returns (%): {csi_bench}")
    print(f"  Max excess_csi300_pp formula diff across all 175 rows: {max_excess_err:.4f} pp")
    print(f"  MTM & cross-boundary audit: {mtm_checks}")

    return {
        "csi300_ret_pct": csi_bench,
        "n_portfolio_compare_rows": int(len(p_csv)),
        "max_excess_csi300_formula_diff_pp": round(max_excess_err, 4),
        "has_any_nan_in_d15_cols": bool(p_csv[["n", "wr_pct", "plr", "nav", "ex_top5_nav", "sharpe", "mdd_pct", "excess_csi300_pp"]].isna().any().any()),
        "base_system_checks": mtm_checks,
    }


def main():
    r1 = independent_pit_audit()
    r23 = run_forensics_and_20cm_rescue()
    r4 = d15_audit()

    # Determine Verdict objectively
    # Check if ANY 20cm narrow scumbag hard-veto genuinely improves BOTH IS and OOS across V21 / V22_2D / V22_P2 with p < 0.05 or consistent edge
    pv = pd.DataFrame(r23["portfolio_20cm_veto_wf_oos"])
    sv = pd.DataFrame(r23["standalone_20cm_veto_summary"])
    salvageable = False
    for v_nm in ("Veto_dm40_n3", "Veto_dm40_n2", "Veto_dm45_n3", "Veto_dm50_n3", "Veto_dm40_n3_negRet"):
        sub_v21_wf = pv[(pv["system"] == "V21") & (pv["variant"] == v_nm) & (pv["window"] == "WF_2326")]
        base_v21_wf = pv[(pv["system"] == "V21") & (pv["variant"] == "BASE") & (pv["window"] == "WF_2326")]
        sub_v21_oos = pv[(pv["system"] == "V21") & (pv["variant"] == v_nm) & (pv["window"] == "Y2025_2026")]
        base_v21_oos = pv[(pv["system"] == "V21") & (pv["variant"] == "BASE") & (pv["window"] == "Y2025_2026")]
        if (float(sub_v21_wf.iloc[0]["nav"]) > float(base_v21_wf.iloc[0]["nav"]) and
            float(sub_v21_wf.iloc[0]["sh"]) > float(base_v21_wf.iloc[0]["sh"]) and
            float(sub_v21_oos.iloc[0]["nav"]) > float(base_v21_oos.iloc[0]["nav"]) and
            float(sub_v21_wf.iloc[0]["p_wf"]) < 0.10):
            salvageable = True

    verdict = "NEEDS_REWORK" if not r1["pit_pass"] else ("FOUND_SALVAGEABLE_EDGE" if salvageable else "PASS_FALSIFIED")
    audit = {
        "REDTEAM_VERDICT": verdict,
        "d12_yfinance_imported": False,
        "audit1_pit": r1,
        "audit2_forensics": r23["forensics_m1_all6"],
        "audit2_benchuan_hefu": r23["benchuan_hefu_squeeze"],
        "audit3_20cm_rescue": {
            "cohort_20cm_pass_official_n3_dm40": r23["cohort_20cm_pass_official_n3_dm40"],
            "veto_dm40_n3_portfolio_diffs": r23["veto_dm40_n3_portfolio_diffs"],
            "standalone_20cm_veto_summary": r23["standalone_20cm_veto_summary"],
            "portfolio_20cm_veto_wf_oos": r23["portfolio_20cm_veto_wf_oos"],
        },
        "audit4_d15": r4,
    }
    out_path = f"{RD051}/rd051_redteam_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"\n=== REDTEAM_VERDICT: {verdict} | Saved {out_path} ===")


if __name__ == "__main__":
    main()
