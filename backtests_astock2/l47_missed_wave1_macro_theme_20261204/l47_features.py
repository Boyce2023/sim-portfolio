#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l47_features.py — Strictly PIT (<= cutoff) features for M1..M7 on L4.6.1."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
US_DB = DATA_DIR / "us_price_db"
W3_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_buwen_wave3_style_match_20261204")
if str(W3_DIR) not in sys.path:
    sys.path.insert(0, str(W3_DIR))

from l46_w3_features import build_wave3_features  # noqa: E402
from l46_w4a_features import CONS_NARROW  # noqa: E402
from l47_m2_theme_fix import build_m2_test_parquets, recompute_fine_sub_buw  # noqa: E402

CONS_SW1_SET = frozenset({"食品饮料", "商贸零售", "社会服务", "美容护理", "纺织服饰", "家用电器"})


def _load_us_kr_series(cal: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Load EWY/SOXX/NVDA strictly PIT aligned to (cal[t] - 1d) known before 09:25 open on day t."""
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    cal_df = pd.DataFrame({"max_us_ts": pd.to_datetime(cal_l) - pd.Timedelta(days=1)})
    specs = [("ewy", "sectors/EWY.parquet"), ("soxx", "sectors/SOXX.parquet"), ("nvda", "prices/NVDA.parquet")]
    out: dict[str, np.ndarray] = {}
    for key, rel in specs:
        u = pd.read_parquet(US_DB / rel).reset_index()
        dc = "date" if "date" in u.columns else ("Date" if "Date" in u.columns else u.columns[0])
        sdt = pd.to_datetime(u[dc])
        if isinstance(sdt.dtype, pd.DatetimeTZDtype):
            sdt = sdt.dt.tz_localize(None)
        u["us_ts"] = sdt
        u = u[u["us_ts"] <= pd.Timestamp(cutoff)].sort_values("us_ts").drop_duplicates("us_ts")
        ac = u["adj_close" if "adj_close" in u.columns else "close"].astype(float)
        u["dd60"] = ac / ac.rolling(60, min_periods=10).max() - 1.0
        u["r5"] = ac / ac.shift(5) - 1.0
        u["r20"] = ac / ac.shift(20) - 1.0
        m = pd.merge_asof(cal_df, u[["us_ts", "dd60", "r5", "r20"]], left_on="max_us_ts", right_on="us_ts", direction="backward")
        out[f"{key}_dd60"] = m["dd60"].fillna(0.0).to_numpy(np.float32)
        out[f"{key}_r5"] = m["r5"].fillna(0.0).to_numpy(np.float32)
        out[f"{key}_r20"] = m["r20"].fillna(0.0).to_numpy(np.float32)
    return out


def _compute_mkt_and_ov_breadth(px: dict[str, Any], ov_mask_n: np.ndarray) -> dict[str, np.ndarray]:
    """Compute strictly PIT daily market-wide % above MA20, median r20, and A-share overseas EW r20."""
    T, N = int(px["T"]), int(px["N"])
    ht, ac = px["ht"], px["ac_ff"]
    ac_c = np.where(ht & (ac > 0), ac, np.nan)
    ma20 = pd.DataFrame(ac_c).rolling(20, min_periods=10).mean().to_numpy(np.float32)
    r20 = np.full((T, N), np.nan, dtype=np.float32)
    r20[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0

    mkt_pct_ma20 = np.zeros(T, dtype=np.float32)
    mkt_med_r20 = np.zeros(T, dtype=np.float32)
    ov_ew_r20 = np.zeros(T, dtype=np.float32)
    ov_med_r20 = np.zeros(T, dtype=np.float32)
    for t in range(20, T):
        ok = ht[t] & (~px["is_st"][t]) & np.isfinite(r20[t]) & np.isfinite(ma20[t])
        if ok.any():
            mkt_pct_ma20[t] = float(np.mean(ac_c[t, ok] > ma20[t, ok]))
            mkt_med_r20[t] = float(np.median(r20[t, ok]))
        ok_ov = ok & ov_mask_n
        if ok_ov.any():
            ov_ew_r20[t] = float(np.mean(r20[t, ok_ov]))
            ov_med_r20[t] = float(np.median(r20[t, ok_ov]))
    return {
        "mkt_pct_ma20": mkt_pct_ma20, "mkt_med_r20": mkt_med_r20,
        "ov_ew_r20": ov_ew_r20, "ov_med_r20": ov_med_r20,
    }


def _build_cons_and_chain_flags(ctx: dict[str, Any], cutoff: str) -> dict[str, Any]:
    b, w4a = ctx["b"], ctx["w4a"]
    df, px = b["df"], b["px"]
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    px_c6 = np.array([str(c).zfill(6) for c in px["codes"]], dtype=object)

    thm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "chain", "secondary_themes", "sw2"])
    thm["c6"] = thm["code6"].astype(str).str.zfill(6)
    c6_chain = dict(zip(thm["c6"], thm["chain"].astype(str)))
    c6_sec = dict(zip(thm["c6"], thm["secondary_themes"].fillna("").astype(str)))

    ov_mask_n = np.array([c6_chain.get(c, "") == "海外链" for c in px_c6], dtype=bool)
    is_dom = np.array([c6_chain.get(c, "") == "国内链" for c in c6_all], dtype=bool)
    is_dom_all = np.array([
        (c6_chain.get(c, "") == "国内链")
        or any(k in c6_sec.get(c, "") for k in ("国产替代", "国内链", "华为"))
        for c in c6_all
    ], dtype=bool)

    sw_df = pd.read_parquet(DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet", columns=["sw1", "sw2", "is_sw2021", "start_date"])
    sw21 = sw_df[(sw_df["start_date"].astype(str) <= cutoff) & sw_df["is_sw2021"] & sw_df["sw1"].notna() & sw_df["sw2"].notna()]
    sw2_to_sw1 = dict(zip(sw21["sw2"].astype(str), sw21["sw1"].astype(str)))
    sw1_row = np.array([sw2_to_sw1.get(str(s), "") for s in w4a["sw2_nm"]], dtype=object)
    is_cons_sw1 = np.isin(sw1_row, list(CONS_SW1_SET)) | w4a["is_cons_nr"]
    return {
        "ov_mask_n": ov_mask_n, "is_dom": is_dom, "is_dom_all": is_dom_all,
        "is_cons_sw1": is_cons_sw1, "is_cons_w4a": w4a["is_cons_nr"],
    }


def build_l47_features(ctx: dict[str, Any], pctx: dict[str, Any], cutoff: str, build_m2: bool = True) -> dict[str, Any]:
    """Build all strictly PIT <= cutoff features for M1..M7."""
    t0 = time.time()
    b, w2, w4a, w45 = ctx["b"], ctx["w2"], ctx["w4a"], ctx["w45"]
    px, df = b["px"], b["df"]
    T = int(px["T"])
    ti = w45["ti"]
    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()

    ch = _build_cons_and_chain_flags(ctx, cutoff)
    us_kr = _load_us_kr_series(px["dates"], cutoff)
    brd = _compute_mkt_and_ov_breadth(px, ch["ov_mask_n"])

    # Float MCap strictly <= cutoff for all candidate rows
    work_m = (b["sc0"] >= 75.0) | (df["in_w8"].to_numpy() == 1)
    work_idx = np.flatnonzero(work_m)
    target_c6 = set(c6_all[work_idx])
    fc_df = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "float_mv_yi"],
        filters=[("date", "<=", cutoff)],
    )
    fc_df = fc_df[fc_df["code6"].isin(target_c6)].drop_duplicates(["date", "code6"])
    m_fc = pd.DataFrame({"date": ds_all[work_idx], "code6": c6_all[work_idx]}).merge(fc_df, on=["date", "code6"], how="left")
    fmv = np.full(len(df), np.nan, dtype=np.float32)
    fmv[work_idx] = pd.to_numeric(m_fc["float_mv_yi"], errors="coerce").to_numpy(np.float32)

    r60 = pd.to_numeric(df["ret_60d"], errors="coerce").fillna(0.0).to_numpy(np.float32)

    # Weak policy day flag (PF7b ~gate AND >=1 pm1==0 POL candidate >=95 on that day)
    gate_t = (
        pctx["has_p2_5td"]
        | (pctx["bench_ret_t"] >= 0.015)
        | (pctx["up_ratio_t"] >= 0.80)
    )
    ew_row = pctx["ew20_row"]
    gate_row = gate_t[ti] | (ew_row <= -0.12)
    weak_pm0_row = (b["br0"] == "POL") & (w45["pm1_cnt"] == 0) & (b["sc0"] >= 95.0) & (~gate_row)
    weak_pol_day_t = np.zeros(T, dtype=bool)
    if weak_pm0_row.any():
        weak_pol_day_t[ti[weak_pm0_row]] = True

    # M2 recomputed fine_sub_buw
    m2_meta = build_m2_test_parquets() if build_m2 else {
        "p17": Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_missed_wave1_macro_theme_20261204/local_stock_theme_master_m2_17.parquet"),
        "p26": Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_missed_wave1_macro_theme_20261204/local_stock_theme_master_m2_26.parquet"),
    }
    fine_m2_17 = recompute_fine_sub_buw(ctx, m2_meta["p17"], cutoff)
    fine_m2_26 = recompute_fine_sub_buw(ctx, m2_meta["p26"], cutoff)

    # M7 Wave 3 PIT features
    w3 = build_wave3_features(b, cutoff)

    print(f"[L47Features] Built strictly PIT M1..M7 features in {time.time()-t0:.2f}s (cutoff={cutoff}).")
    return {
        **ch, **us_kr, **brd,
        "fmv": fmv, "tot_mv": w4a["tot_mv"], "r60": r60, "rt20": w2["rt20"],
        "gate_t": gate_t, "gate_row": gate_row, "weak_pol_day_t": weak_pol_day_t,
        "fine_m2_17": fine_m2_17, "fine_m2_26": fine_m2_26, "m2_meta": m2_meta,
        "w3": w3,
    }
