#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4b_trunc_and_raw_audit.py — 2024-12-31 Truncation Parity + Raw a_daily/delisted Price Verification."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from step1_factor_atlas_and_is_primitives import compute_causal_mode_b
from v40_common import CACHE_DIR, IS_LO, W8_CACHE, compute_quantile_mono, load_w8_parquet, load_w8_px_hub, rss_mb, slice_d15_metrics
from v40_eval_r10 import build_queues_for_arch, run_r10_sim
from v40_scorers import BASE_1A_COLS, BASE_1B_COLS, build_v40_features, build_v40_pools, fit_score_is

assert "yfinance" not in sys.modules, "D12 VIOLATION"

RAW_DAILY = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db/a_daily.parquet")
RAW_DELIST = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet")


def audit_trunc_20241231(target_arches: list[dict[str, Any]], core_specs: dict[str, Any], scalers_is: dict[str, Any]) -> dict[str, Any]:
    """Verify exact <=2024-12-31 truncation parity against FULL sliced to 2024-12-31."""
    cutoff = "2024-12-31"
    px_t = load_w8_px_hub(cutoff)
    df1a_t = load_w8_parquet(W8_CACHE / "w8_feat_1a_trunc.parquet", columns=BASE_1A_COLS)
    df1b_t = load_w8_parquet(W8_CACHE / "w8_feat_1b_trunc.parquet", columns=BASE_1B_COLS)
    fb_idx = np.flatnonzero((df1a_t["is_zt"].to_numpy() == 1) & (df1a_t["streak"].to_numpy() == 1) & (df1b_t["tox_90d_t1_0925"].to_numpy() == 0) & (df1a_t["reg_risk_10d"].to_numpy() == 0))
    mb_sub = compute_causal_mode_b(df1a_t.iloc[fb_idx], px_t, hold_days=10)
    mb_t1_cl = np.full(len(df1a_t), np.nan, dtype=np.float32); mb_t1_zt = np.zeros(len(df1a_t), dtype=np.int8); mb_t2_op = np.full(len(df1a_t), np.nan, dtype=np.float32)
    mb_buy = np.zeros(len(df1a_t), dtype=bool)
    mb_t1_cl[fb_idx], mb_t1_zt[fb_idx], mb_t2_op[fb_idx], mb_buy[fb_idx] = mb_sub["t1_cl_ret"], mb_sub["t1_is_zt"], mb_sub["t2_op_ret"], mb_sub["t2_buyable"]
    feats_t = build_v40_features(df1a_t, df1b_t, mb_t1_cl, mb_t2_op)
    pools_t = build_v40_pools(df1a_t, df1b_t, mb_buy, mb_t1_zt, mb_t1_cl, mb_t2_op)
    meta_t = df1a_t[["date", "code6", "name", "sw2"]].copy()
    scores_t = {cn: fit_score_is(feats_t, sp["spec"], np.zeros(len(df1a_t), dtype=bool), fitted=scalers_is[cn])[0] for cn, sp in core_specs.items()}
    del df1a_t, df1b_t, feats_t, mb_sub
    gc.collect()

    sig9 = pd.read_parquet("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_clean_sparse_rebuild_20261203/step_a_lite_s2_and_w6b/lite_s2_signals.parquet")
    sig9 = sig9[sig9["date"].astype(str) <= cutoff].reset_index(drop=True)
    sig9["code6"] = sig9["code6"].astype(str).str.zfill(6)
    sig9_m = sig9[["date", "code6", "name", "sw2"]].copy()
    sc9 = sig9["score"].to_numpy(float); tie9 = sig9["tie_score"].to_numpy(float)
    p9 = (sig9["pass_flag"].to_numpy() == 1) & sig9["buyable_v3"].to_numpy(bool)

    out = {}
    for arch in target_arches:
        nm = arch["name"]
        tr_full = pd.read_csv(CACHE_DIR / "trades_by_arch" / f"trades_{nm}.csv")
        tr_full_sub = tr_full[(tr_full["exit_date"].astype(str) <= cutoff) & (tr_full["exit_reason"] != "HOLDING_OPEN_EOD")].reset_index(drop=True)
        qoff_t = build_queues_for_arch(arch, px_t, meta_t, scores_t, pools_t, core_specs, sig9_m, sc9, tie9, p9, cutoff)
        sim_t = run_r10_sim(px_t, qoff_t, arch, IS_LO, cutoff, 30.0, 0.0, 1.0, False)
        tr_t = sim_t["trades"]
        tr_t_sub = tr_t[(tr_t["exit_date"].astype(str) <= cutoff) & (tr_t["exit_reason"] != "HOLDING_OPEN_EOD")].reset_index(drop=True) if len(tr_t) else tr_t
        m_t = slice_d15_metrics(sim_t, IS_LO, cutoff, False)
        same_n = len(tr_full_sub) == len(tr_t_sub)
        max_ret_diff = float(np.max(np.abs(tr_full_sub["ret"].to_numpy() - tr_t_sub["ret"].to_numpy()))) if (same_n and len(tr_t_sub) > 0) else (0.0 if same_n else 999.0)
        same_codes = list(tr_full_sub["code"].astype(str).str.zfill(6)) == list(tr_t_sub["code"].astype(str).str.zfill(6)) if same_n else False
        drift = 0.0 if (same_n and same_codes and max_ret_diff <= 1e-8) else max_ret_diff
        out[nm] = {"trunc_mult": m_t["mult"], "n_closed_trunc": int(len(tr_t_sub)), "completed_match": bool(same_n and same_codes), "max_ret_diff": drift, "truncation_drift": drift}
        print(f"  [TRUNC {nm:22s}] n_closed={len(tr_t_sub)} match={same_n and same_codes} drift={drift:.2e}", flush=True)
    return out


def audit_raw_prices(target_names: list[str]) -> dict[str, Any]:
    """Verify every trade's entry_adj_px & exit_adj_px against raw a_daily.parquet + a_delisted_daily.parquet."""
    all_tks = set()
    for nm in target_names:
        tr = pd.read_csv(CACHE_DIR / "trades_by_arch" / f"trades_{nm}.csv", usecols=["ticker"])
        all_tks.update(tr["ticker"].astype(str).tolist())
    tk_list = sorted(all_tks)

    dfs = []
    for p in (RAW_DAILY, RAW_DELIST):
        if p.exists():
            df = pd.read_parquet(
                p, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"],
                filters=[("ticker", "in", tk_list)],
            )
            if len(df) == 0:
                continue
            df["date"] = df["date"].astype(str).str[:10]
            fac = df["adj_close"].astype(np.float64) / np.maximum(df["close"].astype(np.float64), 1e-9)
            df["adj_open"] = df["open"].astype(np.float64) * fac
            dfs.append(df[["ticker", "date", "open", "high", "low", "close", "adj_open", "adj_close", "volume"]])
    raw = pd.concat(dfs, ignore_index=True).drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"])
    raw["prev_close"] = raw.groupby("ticker")["close"].shift(1)
    raw = raw.set_index(["ticker", "date"])
    del dfs; gc.collect()

    out = {}
    for nm in target_names:
        tr = pd.read_csv(CACHE_DIR / "trades_by_arch" / f"trades_{nm}.csv")
        max_rel_err, max_abs_err, same_day_sw, susp_viol, yizi_buy, dt_sell = 0.0, 0.0, 0, 0, 0, 0
        prev_ex = ""
        for _, r in tr.iterrows():
            tk = str(r["ticker"])
            ed, xd = str(r["entry_date"]), str(r["exit_date"])
            if prev_ex and ed <= prev_ex:
                same_day_sw += 1
            prev_ex = xd
            if (tk, ed) in raw.index:
                re = raw.loc[(tk, ed)]
                ae = abs(float(r["entry_adj_px"]) - float(re["adj_open"]))
                max_abs_err = max(max_abs_err, ae)
                max_rel_err = max(max_rel_err, ae / max(float(re["adj_open"]), 1e-6))
                if float(re["volume"]) <= 0: susp_viol += 1
                if float(re["open"]) == float(re["high"]) == float(re["low"]) == float(re["close"]): yizi_buy += 1
            if (tk, xd) in raw.index:
                rx = raw.loc[(tk, xd)]
                ref_px = float(rx["adj_close"]) if str(r["exit_reason"]) == "HOLDING_OPEN_EOD" else float(rx["adj_open"])
                ax = abs(float(r["exit_adj_px"]) - ref_px)
                max_abs_err = max(max_abs_err, ax)
                max_rel_err = max(max_rel_err, ax / max(ref_px, 1e-6))
                if float(rx["volume"]) <= 0: susp_viol += 1
                if str(r["exit_reason"]) != "HOLDING_OPEN_EOD" and np.isfinite(rx["prev_close"]) and rx["prev_close"] > 0:
                    lim = 0.20 if tk.startswith(("30", "68")) else 0.10
                    if float(rx["open"]) <= float(rx["prev_close"]) * (1.0 - lim + 0.005) and float(rx["open"]) == float(rx["low"]) == float(rx["high"]):
                        dt_sell += 1
        ok = bool(max_rel_err < 1e-5 and same_day_sw == 0 and susp_viol == 0 and yizi_buy == 0 and dt_sell == 0)
        out[nm] = {"n_trades": int(len(tr)), "max_rel_px_err": max_rel_err, "max_abs_px_err": max_abs_err, "same_day_switches": same_day_sw, "susp_violations": susp_viol, "yizi_buy": yizi_buy, "dt_sell": dt_sell, "pass": ok}
        print(f"  [RAW {nm:24s}] n={len(tr):3d} rel_err={max_rel_err:.2e} same_day={same_day_sw} susp={susp_viol} yizi={yizi_buy} dt_s={dt_sell} PASS={ok}", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    r9 = json.loads((CACHE_DIR / "r9_v40_frozen.json").read_text())
    target_names = ["S2_9A_Solo", "S2_9A_h9>A1_h6fl3", "S2_9A_h10>A1_h6fl3", "EXO_POL>S2_9A", "A1_Lite", "V4_Unif_h5", "S2_9A>UNIF_h6"]
    target_arches = [a for a in r9["architectures"] if a["name"] in target_names]

    print("=== Step 4b Part 1: 2024-12-31 Truncation Parity Audit ===", flush=True)
    trunc_res = audit_trunc_20241231(target_arches, r9["core_specs"], r9["scalers_is_frozen"])
    gc.collect()

    print("\n=== Step 4b Part 2: Raw a_daily + a_delisted_daily Trade Price Verification ===", flush=True)
    raw_res = audit_raw_prices(target_names)

    sig9 = pd.read_parquet("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v40_clean_sparse_rebuild_20261203/step_a_lite_s2_and_w6b/lite_s2_signals.parquet")
    ds9 = sig9["date"].astype(str).to_numpy()
    sc9_rank = sig9["score"].to_numpy(float) * 100.0 + sig9["tie_score"].to_numpy(float)
    y9 = sig9["ret_10d_net"].to_numpy(float)
    s29a_mono = {}
    for ep, em in [("IS", ds9 <= "2023-12-31"), ("VAL_EX924", (ds9 >= "2024-01-01") & (ds9 <= "2025-06-30") & (~((ds9 >= "2024-09-24") & (ds9 <= "2024-10-10")))), ("OOS_EX924", (ds9 >= "2024-01-01") & (~((ds9 >= "2024-09-24") & (ds9 <= "2024-10-10")))), ("VAULT", ds9 >= "2025-07-01")]:
        qm = compute_quantile_mono(sc9_rank[em], y9[em], 6)
        s29a_mono[ep] = {"n": qm["n"], "sp": qm["bin_spearman"], "b6": qm["bins"][-1]["mean_pct"]}
    print("\n=== S2_9A Score+Tie Monotonicity ===", s29a_mono)

    (CACHE_DIR / "r10_trunc_raw_audit.json").write_text(json.dumps({"truncation": trunc_res, "raw_price_audit": raw_res, "s2_9a_monotonicity": s29a_mono}, indent=2, ensure_ascii=False))
    print(f"[Step 4b DONE in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
