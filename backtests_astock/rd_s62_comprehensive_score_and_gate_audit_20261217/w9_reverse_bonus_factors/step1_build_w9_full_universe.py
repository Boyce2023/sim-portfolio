#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_w9_full_universe.py — Build 5Y full candidate pool (incl. near-threshold & blocked) with strict causal <= ws_date features."""
from __future__ import annotations

import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from _w9_common import CACHE_DIR, RD_PREV, SIM, W1_OH_DIR, W1_PREZT_DIR, W4_DIR
import _w9_pool_loader as wpl  # noqa: E402

for _p in (W1_OH_DIR, W1_PREZT_DIR, RD_PREV, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from step1_build_overhead_features import compute_ws_overhead_features, load_stock_series_with_amt  # noqa: E402
from step1_build_w1_prezt_features import compute_prezt_features  # noqa: E402
from _prior_surge_features import find_wave_start_idx  # noqa: E402
import step3_portfolio_ablation as p3  # noqa: E402
import s5_regime_engine as s5e  # noqa: E402


def _attach_s5_2to3(df: pd.DataFrame, mkt_amt_t: dict[str, float]) -> pd.DataFrame:
    m23 = (df["sid"] == "s_2to3") & df["gates_active"].astype(bool) & (df["score"].astype(float) >= 75.0)
    anc = np.zeros(len(df), dtype=float)
    ref3 = np.zeros(len(df), dtype=float)
    sub = df.loc[m23, ["sig_date", "code6", "plate"]].copy()
    groups = list(sub.groupby("sig_date", sort=False))
    for gi, (sd, grp) in enumerate(groups):
        sd_s = str(sd)[:10]
        amt_t = float(mkt_amt_t.get(sd_s, 0.0))
        if amt_t < 1.3:
            continue
        w10 = 0.5 if amt_t < 1.7 else 1.0
        reg = {"sig_date": sd_s, "mkt_amt_t": amt_t, "tier_label": f"T{w10}", "w_05_10_10": w10}
        codes = [str(c).zfill(6) for c in grp["code6"].tolist()]
        plates = {str(r.code6).zfill(6): str(r.plate or "") for r in grp.itertuples(index=False)}
        fmap = s5e.compute_live_s5_features(sd_s, codes, kpl_plates_by_code=plates)
        for idx, r in grp.iterrows():
            c6 = str(r["code6"]).zfill(6)
            res = s5e.apply_s5_2to3_rank1(c6, 90.0, sd_s, pass_thr=90.0, features=fmap[c6], kpl_plates_by_code=plates, regime=reg)
            anc[idx], ref3[idx] = float(res["delta_anc"]), float(res["delta_ref3"])
        if (gi + 1) % 100 == 0:
            print(f"  [s5_2to3 progress {gi+1}/{len(groups)}]", flush=True)
    out = df.copy()
    out["score_pre_s5"] = out["score"].astype(float)
    out["s5_delta_anc"] = anc
    out["s5_delta_ref3"] = ref3
    out.loc[m23, "score"] = out.loc[m23, "score_pre_s5"] + anc[m23] + ref3[m23]
    out["margin"] = out["score"].astype(float) - out["thr"].astype(float)
    return out


def _attach_causal_features(df: pd.DataFrame, stk_map: dict[str, dict[str, Any]]) -> pd.DataFrame:
    n = len(df)
    ws_dates = [""] * n
    wave_lens = np.zeros(n, dtype=int)
    feat_keys = [
        "ws_is_zt", "ret_pre5", "ret_pre10", "ret_pre20", "ret_pre30",
        "runup_pre10_hl", "runup_pre20_hl", "yang_ratio_20d", "up_days_ratio_20d", "bias20_pre",
        "sum_turn_pre20", "avg_turn_pre20", "turn_ratio_10_20",
        "zt_cnt_pre5", "zt_cnt_pre10", "zt_cnt_pre20", "zt_cnt_pre60", "max_consec_zt_pre20",
        "days_since_last_zt_pre10", "days_since_last_zt_pre20",
        "post_zt_cum_ret_10d", "post_zt_cum_ret_20d", "post_zt_min_dd_20d",
        "dd10_hl", "dd20_hl", "dd30_hl", "dd60_hl", "pos20_cc", "pos20_hl",
        "runup_20d_hl", "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "days_since_peak_60d",
    ]
    cols_buf: dict[str, list[Any]] = {k: [np.nan] * n for k in feat_keys}
    cols_buf["ws_is_zt"] = [False] * n

    for i, r in enumerate(df.itertuples(index=False)):
        c6 = str(r.code6).zfill(6)
        sd = str(r.sig_date)[:10]
        sid = str(r.sid)
        stk = stk_map.get(c6)
        if stk is None or sd not in stk["d2i"]:
            continue
        i_sig = stk["d2i"][sd]
        ws = find_wave_start_idx(stk, i_sig, sid)
        ws_dt = str(stk["dates"][ws])[:10]
        assert ws_dt < sd, f"Causality check failed: {sid} {c6} ws={ws_dt} >= sig={sd}"
        ws_dates[i] = ws_dt
        wave_lens[i] = int(i_sig - ws)
        pz = compute_prezt_features(stk, ws)
        oh = compute_ws_overhead_features(stk, ws)
        merged = {**pz, **oh}
        for k in feat_keys:
            if k in merged:
                cols_buf[k][i] = merged[k]

    out = df.copy()
    out["ws_date"] = ws_dates
    out["curr_wave_len"] = wave_lens
    for k in feat_keys:
        out[k] = cols_buf[k]
    return out


def _apply_fjoint_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sc = out["score"].to_numpy(float).copy()
    m12 = (out["sid"] == "s_1to2").to_numpy(bool) & (
        (out["dd20_hl"].to_numpy(float) < -0.35)
        | (
            out["dd20_hl"].between(-0.35, -0.25, inclusive="left").fillna(False).to_numpy(bool)
            & (out["runup_20d_hl"].fillna(0.0).to_numpy(float) >= 0.25)
            & (out["overhead_amt_ratio_20d"].fillna(0.0).to_numpy(float) >= 0.85)
        )
    )
    sc = np.where(m12, sc - 45.0, sc)
    m34 = (out["sid"] == "s_3to4").to_numpy(bool) & out["dd20_hl"].between(-0.25, -0.10, inclusive="both").fillna(False).to_numpy(bool) & (out["pos20_cc"].fillna(1.0).to_numpy(float) <= 0.50)
    sc = np.where(m34, sc - 15.0, sc)
    ml1 = (out["sid"] == "s_20cm_l1_lowopen").to_numpy(bool) & (out["days_since_peak_60d"].fillna(0.0).to_numpy(float) > 20.0)
    sc = np.where(ml1, sc - 4.0, sc)
    out["score_oh3"] = sc
    out["margin_oh3"] = sc - out["thr"].to_numpy(float)
    return out


def main() -> None:
    t0 = time.time()
    parts = [
        wpl.load_1to2_full(),
        wpl.load_2to3_full(),
        wpl.load_3to4_full(),
        wpl.load_4to5_full(),
        wpl.load_shigh_full(),
        wpl.load_20cm_full(),
    ]
    full = pd.concat(parts, ignore_index=True)
    s5c = pickle.load(open(p3.S5_CACHE, "rb"))
    s6c = pickle.load(open(p3.S6_CACHE, "rb"))
    mkt_amt_t = {**s5c["mkt_amt_t"], **s6c["mkt_amt_t"]}
    full = _attach_s5_2to3(full, mkt_amt_t)
    print(f"[Loaded 8 permanent full pools: {len(full)} rows in {time.time()-t0:.1f}s]", flush=True)

    # Also build transient pools in valid periods
    tr = pickle.load(open(W4_DIR / "_cache/w4_transient3_pools.pkl", "rb"))
    tr_rows = []
    for sid, lo_dt in [("s_5ban", "2026-07-01"), ("s_duli_4b", "2026-10-01"), ("s_duli_kayidong", "2026-10-01")]:
        df_t = tr[sid].copy()
        df_t["buy_date"] = df_t["buy_date"].astype(str).str[:10]
        sd_col = "signal_date" if "signal_date" in df_t.columns else "sig_date"
        df_t = df_t[df_t["buy_date"] >= lo_dt].copy()
        for r in df_t.itertuples(index=False):
            r80 = float(r.net_ret_080)
            if not np.isfinite(r80):
                continue
            tr_rows.append({
                "sid": sid, "buy_date": str(r.buy_date)[:10], "sig_date": str(getattr(r, sd_col))[:10],
                "code6": str(r.code6).zfill(6), "name": str(r.name), "score": float(r.score),
                "net_ret_080": r80, "net_ret_120": float((1.0 + r80) / 0.992 * 0.988 - 1.0),
            })
    d20_csv = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w2_3to4_4to5_high_abn_transient/w2_transient_4strats_trades.csv"
    if d20_csv.exists():
        d20 = pd.read_csv(d20_csv)
        d20 = d20[(d20["strategy_id"] == "s_duli_20cm") & (d20["buy_date"].astype(str) >= "2026-07-01")].copy()
        for r in d20.itertuples(index=False):
            tr_rows.append({
                "sid": "s_duli_20cm", "buy_date": str(r.buy_date)[:10], "sig_date": str(r.sig_date)[:10],
                "code6": str(r.code6).zfill(6), "name": str(r.name), "score": np.nan,
                "net_ret_080": float(r.net_ret_080), "net_ret_120": float(r.net_ret_120),
            })
    tr_df = pd.DataFrame(tr_rows)

    all_codes = set(full["code6"].astype(str).str.zfill(6)) | set(tr_df["code6"].astype(str).str.zfill(6))
    print(f"[Loading stock series for {len(all_codes)} unique codes...]", flush=True)
    stk_map = load_stock_series_with_amt(all_codes)
    print(f"[Loaded {len(stk_map)} stock series in {time.time()-t0:.1f}s]", flush=True)

    full = _attach_causal_features(full, stk_map)
    full = _apply_fjoint_scores(full)
    tr_df = _attach_causal_features(tr_df, stk_map)

    full.to_parquet(CACHE_DIR / "w9_full_pools.parquet", index=False)
    tr_df.to_parquet(CACHE_DIR / "w9_transient_pools.parquet", index=False)
    print(f"[Step 1 DONE in {time.time()-t0:.1f}s | perm={full.shape} | trans={tr_df.shape}]", flush=True)
    for sid, g in full.groupby("sid"):
        g_act = g[g["gates_active"]]
        print(f"  {sid:18s}: total={len(g):4d} gates_ok={len(g_act):4d} pass_p0={int((g_act['margin']>=0).sum()):3d} pass_oh3={int((g_act['margin_oh3']>=0).sum()):3d} near[-20,0)={int(g_act['margin_oh3'].between(-20,-1e-9).sum()):4d}")


if __name__ == "__main__":
    main()
