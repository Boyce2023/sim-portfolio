#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_w1_prezt_features.py — Build strictly causal pre-1B (<= ws_date) bad-pattern feature table."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_S61 = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
W1_S61 = RD_S61 / "w1_1to2_2to3_and_features"
W5_S61 = RD_S61 / "w5_raw_universe_prewave_stepup"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w1_prezt_bad_pattern_penalties"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (W1_S61, W5_S61):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from step1_build_overhead_features import _max_runup_pairs, load_stock_series_with_amt  # noqa: E402
from _w5_features import compute_abn_for_stock, load_index_and_hs300  # noqa: E402


def _max_consec_true(arr: np.ndarray) -> int:
    best = cur = 0
    for v in arr:
        if bool(v):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def compute_prezt_features(stk: dict[str, Any], ws: int) -> dict[str, Any]:
    """Compute strictly causal features up to ws (day right before wave 1st board)."""
    ac, ao, ah, al = stk["ac"], stk["ao"], stk["ah"], stk["al"]
    trn, iz, amt = stk["turn_pct"], stk["is_zt"], stk["amt_yi"]
    ws_c = float(ac[ws])
    feats: dict[str, Any] = {"ws_is_zt": bool(iz[ws])}

    # 1) Net returns pre 5/10/20/30
    for w in (5, 10, 20, 30):
        idx0 = max(0, ws - w)
        c0 = float(ac[idx0])
        feats[f"ret_pre{w}"] = float(ws_c / c0 - 1.0) if (c0 > 0 and ws_c > 0) else np.nan

    # 2) Runup pre 10/20 (hl & cc)
    for w in (10, 20):
        lo_hl = max(0, ws - w + 1)
        lo_cc = max(0, ws - w)
        feats[f"runup_pre{w}_hl"] = _max_runup_pairs(al[lo_hl : ws + 1], ah[lo_hl : ws + 1], strict_after=False)
        feats[f"runup_pre{w}_cc"] = _max_runup_pairs(ac[lo_cc : ws + 1], ac[lo_cc : ws + 1], strict_after=True)

    # 3) Yangxian ratio (close > open) & Up-days ratio (close[t] > close[t-1])
    for w in (10, 20):
        lo = max(0, ws - w + 1)
        cnt = ws - lo + 1
        yang = int(np.sum(ac[lo : ws + 1] > ao[lo : ws + 1])) if cnt > 0 else 0
        feats[f"yang_ratio_{w}d"] = float(yang / cnt) if cnt > 0 else np.nan
        up_cnt = 0
        up_den = 0
        for j in range(max(1, lo), ws + 1):
            if ac[j - 1] > 0:
                up_den += 1
                if ac[j] > ac[j - 1]:
                    up_cnt += 1
        feats[f"up_days_ratio_{w}d"] = float(up_cnt / up_den) if up_den > 0 else np.nan

    # Consecutive up closes ending at ws
    cu = 0
    j = ws
    while j >= 1 and ac[j - 1] > 0 and ac[j] > ac[j - 1]:
        cu += 1
        j -= 1
    feats["consec_up_ws"] = int(cu)

    # 4) Moving average bias pre-1B (strictly <= ws)
    for w in (10, 20, 60):
        lo = max(0, ws - w + 1)
        ma = float(np.mean(ac[lo : ws + 1])) if ws >= lo else np.nan
        feats[f"bias{w}_pre"] = float(ws_c / ma - 1.0) if (np.isfinite(ma) and ma > 0) else np.nan

    # 5) Turnover & amount pre 10/20
    for w in (10, 20):
        lo = max(0, ws - w + 1)
        t_w = trn[lo : ws + 1]
        a_w = amt[lo : ws + 1]
        feats[f"sum_turn_pre{w}"] = float(np.nansum(t_w))
        feats[f"avg_turn_pre{w}"] = float(np.nanmean(t_w)) if len(t_w) > 0 else np.nan
        feats[f"sum_amt_pre{w}"] = float(np.nansum(a_w))
    feats["turn_ratio_10_20"] = (
        float(feats["avg_turn_pre10"] / feats["avg_turn_pre20"])
        if (np.isfinite(feats["avg_turn_pre20"]) and feats["avg_turn_pre20"] > 1e-6)
        else np.nan
    )

    # 6) Prior ZT counts, consecutive ZT streak, and post-ZT cumulative return (step-up)
    for w in (5, 10, 20, 60):
        lo = max(0, ws - w + 1)
        feats[f"zt_cnt_pre{w}"] = int(np.sum(iz[lo : ws + 1]))
    feats["max_consec_zt_pre20"] = _max_consec_true(iz[max(0, ws - 19) : ws + 1])

    for w in (10, 20, 60):
        lo = max(0, ws - w + 1)
        z_idx = [k for k in range(lo, ws + 1) if bool(iz[k])]
        if z_idx:
            lz = z_idx[-1]
            fz = z_idx[0]
            feats[f"days_since_last_zt_pre{w}"] = int(ws - lz)
            feats[f"post_zt_cum_ret_{w}d"] = float(ws_c / ac[lz] - 1.0) if ac[lz] > 0 else np.nan
            feats[f"post_first_zt_cum_ret_{w}d"] = float(ws_c / ac[fz] - 1.0) if ac[fz] > 0 else np.nan
            feats[f"post_zt_min_dd_{w}d"] = float(np.min(ac[lz : ws + 1]) / ac[lz] - 1.0) if ac[lz] > 0 else np.nan
        else:
            feats[f"days_since_last_zt_pre{w}"] = 999
            feats[f"post_zt_cum_ret_{w}d"] = np.nan
            feats[f"post_first_zt_cum_ret_{w}d"] = np.nan
            feats[f"post_zt_min_dd_{w}d"] = np.nan

    # 7) Causal abnormal space at ws
    sp10_ws = float(stk["sp10"][ws]) if "sp10" in stk else np.nan
    sp30_ws = float(stk["sp30"][ws]) if "sp30" in stk else np.nan
    feats["sp10_ws"] = sp10_ws
    feats["sp30_ws"] = sp30_ws
    feats["min_abn_space_ws"] = float(min(sp10_ws, sp30_ws)) if (np.isfinite(sp10_ws) and np.isfinite(sp30_ws)) else np.nan
    return feats


def attach_pool_meta(df: pd.DataFrame) -> pd.DataFrame:
    """Attach production factor columns from portfolio_pools_enriched.pkl for collinearity checks."""
    with open(RD_PREV / "portfolio_pools_enriched.pkl", "rb") as f:
        pools = pickle.load(f)
    main = pd.concat([pools["v2_plus_a"], pools["v3_plus_a"], pools["v3_ext"][pools["v3_ext"]["buy_date"] > "2026-12-03"]], ignore_index=True)
    main = main[~main["is_untrig"].astype(bool)].copy()
    main["buy_date"] = main["buy_date"].astype(str).str[:10]
    main["code6"] = main["code6"].astype(str).str.zfill(6)
    meta_cols = [
        "sid", "buy_date", "code6", "open_ret", "prev_turn_pct", "prev_amt_yi", "prev_amt_ratio_20d",
        "zt60", "w250", "b1_250", "b1_60", "c1k_dist_ma20", "inst", "sr", "yz20", "p_zt_cnt",
        "score_pre_c2", "c2_yield_pen", "us_bear_sev", "space_10d100_t1", "space_30d200_t1",
    ]
    keep = [c for c in meta_cols if c in main.columns]
    sub = main[keep].drop_duplicates(["sid", "buy_date", "code6"]).rename(columns={"sid": "strategy_id"})
    out = df.copy()
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["code6_norm"] = out["code6"].astype(str).str.zfill(6)
    merged = out.merge(sub, left_on=["strategy_id", "buy_date", "code6_norm"], right_on=["strategy_id", "buy_date", "code6"], how="left", suffixes=("", "_pool"))
    if "code6_pool" in merged.columns:
        merged = merged.drop(columns=["code6_pool"])
    return merged.drop(columns=["code6_norm"])


def main() -> None:
    t0 = time.time()
    base = pd.read_parquet(W5_S61 / "s61_enriched_with_stepup.parquet")
    base["ws_date"] = base["ws_date"].astype(str).str[:10]
    base["sig_date"] = base["sig_date"].astype(str).str[:10]
    base["buy_date"] = base["buy_date"].astype(str).str[:10]
    assert int((base["ws_date"] >= base["sig_date"]).sum()) == 0, "Causality violated: ws_date >= sig_date"

    all_codes: set[str] = set()
    for r in base.itertuples(index=False):
        if r.legs_codes:
            all_codes.update(str(x).zfill(6) for x in str(r.legs_codes).split("|"))
        else:
            all_codes.add(str(r.code6).zfill(6))

    stk_map = load_stock_series_with_amt(all_codes)
    _, idx_d2i, imaps, _ = load_index_and_hs300()
    for c6, stk in stk_map.items():
        p2 = c6[:2] if c6[:2] in imaps else ("60" if c6.startswith(("6", "9")) else "00")
        ld = np.full(len(stk["dates"]), 999.0, dtype=np.float64)  # list_days placeholder (historical signals all seasoned)
        sp10, sp30 = compute_abn_for_stock(stk["dates"], stk["ac"], ld, idx_d2i, imaps[p2])
        stk["sp10"] = sp10
        stk["sp30"] = sp30

    rows: list[dict[str, Any]] = []
    for r in base.itertuples(index=False):
        ws_dt = str(r.ws_date)
        if str(r.strategy_id) == "s_fangong" and r.legs_codes:
            sub = [compute_prezt_features(stk_map[lc.zfill(6)], stk_map[lc.zfill(6)]["d2i"][ws_dt]) for lc in str(r.legs_codes).split("|")]
            agg: dict[str, Any] = {}
            for k in sub[0].keys():
                if isinstance(sub[0][k], bool):
                    agg[k] = any(bool(x[k]) for x in sub)
                else:
                    vals = [float(x[k]) for x in sub if pd.notna(x[k]) and float(x[k]) < 900]
                    agg[k] = float(np.mean(vals)) if vals else (999 if "days_since" in k else np.nan)
            rows.append(agg)
        else:
            stk = stk_map[str(r.code6).zfill(6)]
            rows.append(compute_prezt_features(stk, stk["d2i"][ws_dt]))

    f_df = pd.DataFrame(rows)
    out = pd.concat([base.reset_index(drop=True), f_df.reset_index(drop=True)], axis=1)

    # Derived boolean pattern flags (strictly <= ws_date)
    out["no_zt_slow_climb_20_15"] = (out["zt_cnt_pre20"] == 0) & (out["ret_pre20"] >= 0.15)
    out["no_zt_slow_climb_20_20"] = (out["zt_cnt_pre20"] == 0) & (out["ret_pre20"] >= 0.20)
    out["no_zt_slow_climb_20_30"] = (out["zt_cnt_pre20"] == 0) & (out["ret_pre20"] >= 0.30)
    out["shallow_pb_slow_rise_20_15"] = (out["ret_pre20"] >= 0.15) & (out["dd20_hl"] > -0.10)
    out["shallow_pb_slow_rise_20_20"] = (out["ret_pre20"] >= 0.20) & (out["dd20_hl"] > -0.10)
    out["stepup_gt0_10d"] = (out["zt_cnt_pre10"] >= 1) & (out["post_zt_cum_ret_10d"] > 0.0)
    out["stepup_gt5_10d"] = (out["zt_cnt_pre10"] >= 1) & (out["post_zt_cum_ret_10d"] > 0.05)
    out["washout_le0_10d"] = (out["zt_cnt_pre10"] >= 1) & (out["post_zt_cum_ret_10d"] <= 0.0)
    out["stepup_gt0_20d"] = (out["zt_cnt_pre20"] >= 1) & (out["post_zt_cum_ret_20d"] > 0.0)
    out["stepup_gt5_20d"] = (out["zt_cnt_pre20"] >= 1) & (out["post_zt_cum_ret_20d"] > 0.05)
    out["washout_le0_20d"] = (out["zt_cnt_pre20"] >= 1) & (out["post_zt_cum_ret_20d"] <= 0.0)

    out = attach_pool_meta(out)
    out_pq = OUT_DIR / "w1_prezt_features.parquet"
    out.to_parquet(out_pq, index=False)

    # Sanity checks
    d10 = (out["ret_pre10"] - out["prior_net_ret_10d"]).abs().max()
    d20 = (out["ret_pre20"] - out["prior_net_ret_20d"]).abs().max()
    dz20 = (out["zt_cnt_pre20"] - out["prior_zt_cnt_20d"]).abs().max()
    print(f"Saved {out_pq} ({len(out)} rows, {len(out.columns)} cols) in {time.time()-t0:.1f}s")
    print(f"Sanity max diff: ret_pre10={d10:.2e}, ret_pre20={d20:.2e}, zt_cnt_pre20={dz20:.2e}")
    print(f"ws_is_zt count by strategy: {out[out['ws_is_zt']].groupby('strategy_id').size().to_dict()}")


if __name__ == "__main__":
    main()
