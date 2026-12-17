#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_overhead_features.py — Build causal s61_overhead_features_all.parquet & audit 600103."""
from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
RD_OUT = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
W1_OUT = RD_OUT / "w1_1to2_2to3_and_features"

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
ADD_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"


def to_ticker(c6: str) -> str:
    c = str(c6).zfill(6)
    return f"{c}.SH" if c.startswith(("6", "9")) else f"{c}.SZ"


def _max_runup_pairs(arr_lo: np.ndarray, arr_hi: np.ndarray, strict_after: bool = True) -> float:
    n = len(arr_lo)
    if n < 2:
        return 0.0
    best_r = 0.0
    min_v = float(arr_lo[0])
    for j in range(n):
        if strict_after and j == 0:
            continue
        hi_v = float(arr_hi[j])
        if min_v > 0 and hi_v > 0:
            r = hi_v / min_v - 1.0
            if r > best_r:
                best_r = r
        lo_v = float(arr_lo[j])
        if lo_v > 0 and (min_v <= 0 or lo_v < min_v):
            min_v = lo_v
    return float(best_r)


def load_stock_series_with_amt(codes: set[str]) -> dict[str, dict[str, Any]]:
    """Load seamless 2017..2026-12-16 qfq OHLC + amt_yi + float_mv_yi + real_free_mcap_yi + is_zt."""
    clean_codes = sorted({str(c).zfill(6) for c in codes if str(c).strip().isdigit()})
    tickers = [to_ticker(c) for c in clean_codes]

    sfc_cols = [
        "date", "code6", "open", "high", "low", "close", "adj_close", "qfq_factor",
        "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi", "is_zt", "streak",
    ]
    sfc = pq.read_table(SFC_PQ, columns=sfc_cols, filters=[("code6", "in", clean_codes)]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")

    ad_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor", "amount", "oshare", "turn"]
    min_dt = pd.Timestamp("2017-01-01")
    ad1 = pq.read_table(AD_PQ, columns=ad_cols, filters=[("ticker", "in", tickers), ("date", ">=", min_dt)]).to_pandas()
    ad2 = pq.read_table(ADD_PQ, columns=ad_cols, filters=[("ticker", "in", tickers), ("date", ">=", min_dt)]).to_pandas()
    ad = pd.concat([ad1, ad2], ignore_index=True)
    if not ad.empty:
        ad["date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
        ad["code6"] = ad["ticker"].astype(str).str[:6].str.zfill(6)
        ad = ad.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")

    sfc_by = {c: g.reset_index(drop=True) for c, g in sfc.groupby("code6", sort=False)}
    ad_by = {c: g.reset_index(drop=True) for c, g in ad.groupby("code6", sort=False)} if not ad.empty else {}

    out: dict[str, dict[str, Any]] = {}
    for c6 in clean_codes:
        g_s = sfc_by.get(c6)
        if g_s is None or g_s.empty:
            continue
        first_sfc_dt = str(g_s["date"].iloc[0])
        g_a = ad_by.get(c6)
        if g_a is not None and not g_a.empty:
            ov = g_a[g_a["date"] == first_sfc_dt]
            scale = 1.0
            if not ov.empty:
                ac_a = float(ov["adj_close"].iloc[0])
                ac_s = float(g_s["adj_close"].iloc[0])
                if ac_a > 0 and ac_s > 0:
                    scale = ac_s / ac_a
            pre = g_a[g_a["date"] < first_sfc_dt].copy()
        else:
            pre = pd.DataFrame()
            scale = 1.0

        if not pre.empty:
            pre = pre.sort_values("date").reset_index(drop=True)
            ac_p = pre["adj_close"].to_numpy(float) * scale
            qf_p = pre["qfq_factor"].to_numpy(float)
            qf_p = np.where((qf_p > 0) & np.isfinite(qf_p), qf_p / scale, np.nan)
            ao_p = np.where(qf_p > 0, pre["open"].to_numpy(float) / qf_p, ac_p)
            ah_p = np.where(qf_p > 0, pre["high"].to_numpy(float) / qf_p, ac_p)
            al_p = np.where(qf_p > 0, pre["low"].to_numpy(float) / qf_p, ac_p)
            amt_p = pre["amount"].fillna(0.0).to_numpy(float) / 1e8
            fmv_p = (pre["close"].to_numpy(float) * pre["oshare"].fillna(0.0).to_numpy(float)) / 1e8
            rfmv_p = np.full(len(pre), np.nan, dtype=np.float64)
            trn_p = pre["turn"].fillna(0.0).to_numpy(float) * 100.0
            ret_p = np.zeros(len(pre), dtype=np.float64)
            for k in range(1, len(pre)):
                if ac_p[k - 1] > 0 and ac_p[k] > 0:
                    ret_p[k] = ac_p[k] / ac_p[k - 1] - 1.0
            zt_thr = 0.195 if c6.startswith(("30", "68")) else 0.095
            iz_p = ret_p >= zt_thr
            stk_p = np.zeros(len(pre), dtype=np.int32)
            cur = 0
            for k in range(len(pre)):
                cur = cur + 1 if iz_p[k] else 0
                stk_p[k] = cur
            dts_p = pre["date"].tolist()
        else:
            dts_p = []
            ac_p = ao_p = ah_p = al_p = amt_p = fmv_p = rfmv_p = trn_p = np.array([], dtype=np.float64)
            iz_p = np.array([], dtype=bool)
            stk_p = np.array([], dtype=np.int32)

        qf_s = g_s["qfq_factor"].to_numpy(float)
        cl_s = g_s["close"].to_numpy(float)
        ac_s = g_s["adj_close"].to_numpy(float)
        ac_s = np.where((ac_s > 0) & np.isfinite(ac_s), ac_s, np.where(qf_s > 0, cl_s / qf_s, np.nan))
        ao_s = np.where(qf_s > 0, g_s["open"].to_numpy(float) / qf_s, ac_s)
        ah_s = np.where(qf_s > 0, g_s["high"].to_numpy(float) / qf_s, ac_s)
        al_s = np.where(qf_s > 0, g_s["low"].to_numpy(float) / qf_s, ac_s)
        amt_s = g_s["amt_yi"].fillna(0.0).to_numpy(float)
        fmv_s = g_s["float_mv_yi"].to_numpy(float)
        rfmv_s = g_s["real_free_mcap_yi"].to_numpy(float)
        trn_s = g_s["turn_pct"].fillna(0.0).to_numpy(float)
        iz_s = g_s["is_zt"].fillna(False).to_numpy(bool)
        stk_s = g_s["streak"].fillna(0).to_numpy(np.int32)
        dts_s = g_s["date"].tolist()

        if len(stk_p) > 0 and len(stk_s) > 0 and iz_s[0] and stk_p[-1] > 0:
            base_k = int(stk_p[-1])
            for j in range(len(stk_s)):
                if iz_s[j]:
                    stk_s[j] = base_k + j + 1
                else:
                    break

        dts = dts_p + dts_s
        out[c6] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "ac": np.concatenate([ac_p, ac_s]),
            "ao": np.concatenate([ao_p, ao_s]),
            "ah": np.concatenate([ah_p, ah_s]),
            "al": np.concatenate([al_p, al_s]),
            "amt_yi": np.concatenate([amt_p, amt_s]),
            "fmv_yi": np.concatenate([fmv_p, fmv_s]),
            "rfmv_yi": np.concatenate([rfmv_p, rfmv_s]),
            "turn_pct": np.concatenate([trn_p, trn_s]),
            "is_zt": np.concatenate([iz_p, iz_s]),
            "streak": np.concatenate([stk_p, stk_s]),
        }
    return out


def compute_ws_overhead_features(stk: dict[str, Any], ws: int) -> dict[str, Any]:
    """Compute strictly causal drawdown, runup, freshness & overhead volume features at ws."""
    ac, ao, ah, al = stk["ac"], stk["ao"], stk["ah"], stk["al"]
    amt, fmv, rfmv = stk["amt_yi"], stk["fmv_yi"], stk["rfmv_yi"]
    iz, sk = stk["is_zt"], stk["streak"]
    ws_c = float(ac[ws])
    ws_fmv = float(fmv[ws]) if np.isfinite(fmv[ws]) and fmv[ws] > 0 else np.nan
    ws_rfmv = float(rfmv[ws]) if np.isfinite(rfmv[ws]) and rfmv[ws] > 0 else np.nan
    ap_typ = (ao + ah + al + ac) * 0.25

    feats: dict[str, Any] = {
        "ws_close_qfq": ws_c,
        "ws_float_mv_yi": ws_fmv,
        "ws_real_free_mcap_yi": ws_rfmv,
    }

    for w in (10, 20, 30, 60, 250):
        lo = max(0, ws - w + 1)
        ah_w = ah[lo : ws + 1]
        al_w = al[lo : ws + 1]
        ac_w = ac[lo : ws + 1]
        hi_hl = float(np.max(ah_w))
        lo_hl = float(np.min(al_w))
        hi_cc = float(np.max(ac_w))
        lo_cc = float(np.min(ac_w))
        feats[f"dd{w}_hl"] = float(ws_c / hi_hl - 1.0) if hi_hl > 0 else np.nan
        feats[f"dd{w}_cc"] = float(ws_c / hi_cc - 1.0) if hi_cc > 0 else np.nan
        feats[f"pos{w}_hl"] = float((ws_c - lo_hl) / (hi_hl - lo_hl)) if hi_hl > lo_hl + 1e-12 else 0.5
        feats[f"pos{w}_cc"] = float((ws_c - lo_cc) / (hi_cc - lo_cc)) if hi_cc > lo_cc + 1e-12 else 0.5

    for w in (20, 30, 60):
        lo = max(0, ws - w + 1)
        ah_w = ah[lo : ws + 1]
        al_w = al[lo : ws + 1]
        ac_w = ac[lo : ws + 1]
        ap_w = ap_typ[lo : ws + 1]
        amt_w = amt[lo : ws + 1]

        feats[f"runup_{w}d_hl"] = _max_runup_pairs(al_w, ah_w, strict_after=False)
        feats[f"runup_{w}d_cc"] = _max_runup_pairs(ac_w, ac_w, strict_after=True)
        feats[f"zt_cnt_{w}d"] = int(np.sum(iz[lo : ws + 1]))
        feats[f"max_streak_{w}d"] = int(np.max(sk[lo : ws + 1])) if len(ah_w) > 0 else 0

        # Most recent peak in window
        max_hi = float(np.max(ah_w))
        peak_rel = int(np.where(ah_w >= max_hi - 1e-12)[0][-1])
        feats[f"days_since_peak_{w}d"] = int((len(ah_w) - 1) - peak_rel)
        max_cc = float(np.max(ac_w))
        peak_cc_rel = int(np.where(ac_w >= max_cc - 1e-12)[0][-1])
        feats[f"days_since_peak_{w}d_cc"] = int((len(ac_w) - 1) - peak_cc_rel)

        tot_amt = float(np.sum(amt_w))
        mask_typ = ap_w > ws_c
        mask_cls = ac_w > ws_c
        oh_amt_typ = float(np.sum(amt_w[mask_typ]))
        oh_amt_cls = float(np.sum(amt_w[mask_cls]))

        feats[f"overhead_amt_yi_{w}d"] = oh_amt_typ
        feats[f"overhead_amt_ratio_{w}d"] = float(oh_amt_typ / tot_amt) if tot_amt > 1e-9 else 0.0
        feats[f"overhead_amt_yi_close_{w}d"] = oh_amt_cls
        feats[f"overhead_amt_ratio_close_{w}d"] = float(oh_amt_cls / tot_amt) if tot_amt > 1e-9 else 0.0
        feats[f"overhead_turn_{w}d"] = float(oh_amt_typ / ws_fmv) if np.isfinite(ws_fmv) and ws_fmv > 0 else np.nan
        feats[f"overhead_turn_close_{w}d"] = float(oh_amt_cls / ws_fmv) if np.isfinite(ws_fmv) and ws_fmv > 0 else np.nan
        feats[f"overhead_real_turn_{w}d"] = float(oh_amt_typ / ws_rfmv) if np.isfinite(ws_rfmv) and ws_rfmv > 0 else np.nan

        if oh_amt_typ > 1e-9 and ws_c > 0:
            vwap_oh = float(np.sum(amt_w[mask_typ] * ap_w[mask_typ]) / oh_amt_typ)
            feats[f"overhead_vwap_gap_{w}d"] = float(vwap_oh / ws_c - 1.0)
        else:
            feats[f"overhead_vwap_gap_{w}d"] = 0.0

        post_amt = float(np.sum(amt_w[peak_rel:]))
        post_oh = float(np.sum(amt_w[peak_rel:][mask_typ[peak_rel:]]))
        feats[f"post_peak_amt_ratio_{w}d"] = float(post_amt / tot_amt) if tot_amt > 1e-9 else 0.0
        feats[f"post_peak_overhead_ratio_{w}d"] = float(post_oh / tot_amt) if tot_amt > 1e-9 else 0.0

    return feats


def attach_orig_scores(df: pd.DataFrame) -> pd.DataFrame:
    with open(RD_PREV / "portfolio_pools_enriched.pkl", "rb") as f:
        p = pickle.load(f)
    main = pd.concat([p["v2_plus_a"], p["v3_plus_a"], p["v3_ext"][p["v3_ext"]["buy_date"] > "2026-12-03"]], ignore_index=True)
    trig = main[~main["is_untrig"].astype(bool)].copy()
    score_map: dict[tuple[str, str, str], tuple[float, str]] = {}
    for r in trig.itertuples(index=False):
        sid = str(r.sid)
        bd = str(r.buy_date)[:10]
        c6 = str(r.code6) if "|" in str(r.code6) else str(r.code6).zfill(6)
        sc = float(r.score) if pd.notna(getattr(r, "score", np.nan)) else np.nan
        tr = str(getattr(r, "tier", "") or "")
        score_map[(sid, bd, c6)] = (sc, tr)

    orig_sc, orig_tr = [], []
    for r in df.itertuples(index=False):
        c6 = str(r.code6) if "|" in str(r.code6) else str(r.code6).zfill(6)
        sc, tr = score_map.get((str(r.strategy_id), str(r.buy_date)[:10], c6), (np.nan, ""))
        orig_sc.append(sc)
        orig_tr.append(tr)
    df = df.copy()
    df["orig_score"] = orig_sc
    df["orig_tier"] = orig_tr
    return df


def main() -> None:
    t0 = time.time()
    RD_OUT.mkdir(parents=True, exist_ok=True)
    W1_OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(RD_PREV / "unified_trades_with_prior_surge.parquet")
    df = attach_orig_scores(df)

    all_codes: set[str] = {"600103"}
    for r in df.itertuples(index=False):
        if r.legs_codes:
            all_codes.update(str(x).zfill(6) for x in str(r.legs_codes).split("|"))
        else:
            all_codes.add(str(r.code6).zfill(6))

    stk_map = load_stock_series_with_amt(all_codes)
    print(f"Loaded series for {len(stk_map)} codes in {time.time()-t0:.1f}s")

    feat_rows: list[dict[str, Any]] = []
    for r in df.itertuples(index=False):
        ws_dt = str(r.ws_date)[:10]
        sd_dt = str(r.sig_date)[:10]
        assert ws_dt < sd_dt, f"Causality check failed: ws_date={ws_dt} >= sig_date={sd_dt}"

        if str(r.strategy_id) == "s_fangong" and r.legs_codes:
            sub = []
            for lc6 in str(r.legs_codes).split("|"):
                stk = stk_map[lc6.zfill(6)]
                ws = stk["d2i"][ws_dt]
                sub.append(compute_ws_overhead_features(stk, ws))
            agg: dict[str, Any] = {}
            for k in sub[0].keys():
                vals = [float(x[k]) for x in sub if pd.notna(x[k])]
                agg[k] = float(np.mean(vals)) if vals else np.nan
            for k in ("dd20_hl", "dd60_hl"):
                vals = [float(x[k]) for x in sub if pd.notna(x[k])]
                agg[f"{k}_worstleg"] = float(np.min(vals)) if vals else np.nan
            for k in ("overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "runup_20d_hl"):
                vals = [float(x[k]) for x in sub if pd.notna(x[k])]
                agg[f"{k}_maxleg"] = float(np.max(vals)) if vals else np.nan
            feat_rows.append(agg)
        else:
            c6 = str(r.code6).zfill(6)
            stk = stk_map[c6]
            ws = stk["d2i"][ws_dt]
            f = compute_ws_overhead_features(stk, ws)
            f["dd20_hl_worstleg"] = f["dd20_hl"]
            f["dd60_hl_worstleg"] = f["dd60_hl"]
            f["overhead_amt_ratio_20d_maxleg"] = f["overhead_amt_ratio_20d"]
            f["overhead_amt_ratio_60d_maxleg"] = f["overhead_amt_ratio_60d"]
            f["runup_20d_hl_maxleg"] = f["runup_20d_hl"]
            feat_rows.append(f)

    fdf = pd.DataFrame(feat_rows)
    out = pd.concat([df.reset_index(drop=True), fdf.reset_index(drop=True)], axis=1)
    out_pq = RD_OUT / "s61_overhead_features_all.parquet"
    out.to_parquet(out_pq, index=False)
    print(f"Saved {out_pq} ({len(out)} rows, {len(out.columns)} cols) in {time.time()-t0:.1f}s")

    # Audit 600103 青山纸业 on sig_date=2026-12-16 (ws_date=2026-12-15)
    stk_qs = stk_map["600103"]
    ws_qs = stk_qs["d2i"]["2026-12-15"]
    f_qs = compute_ws_overhead_features(stk_qs, ws_qs)
    f_qs["code6"] = "600103"
    f_qs["name"] = "青山纸业"
    f_qs["sig_date"] = "2026-12-16"
    f_qs["ws_date"] = "2026-12-15"
    # Recompute exact fast_1to2_today.py score components on 2026-12-15
    dd20_f = stk_qs["ac"][ws_qs] / float(np.max(stk_qs["ah"][ws_qs - 19 : ws_qs + 1]))
    dd60_f = stk_qs["ac"][ws_qs] / float(np.max(stk_qs["ah"][ws_qs - 59 : ws_qs + 1]))
    pos20_f = (stk_qs["ac"][ws_qs] - float(np.min(stk_qs["al"][ws_qs - 19 : ws_qs + 1]))) / (
        float(np.max(stk_qs["ah"][ws_qs - 19 : ws_qs + 1])) - float(np.min(stk_qs["al"][ws_qs - 19 : ws_qs + 1]))
    )
    zt20_f = int(np.sum(stk_qs["is_zt"][ws_qs - 19 : ws_qs + 1]))
    f_qs["prod_dd20_d0"] = dd20_f
    f_qs["prod_dd60_d0"] = dd60_f
    f_qs["prod_pos20_d0"] = pos20_f
    f_qs["prod_zt_cnt_pre20"] = zt20_f
    f_qs["prod_sc_dd20"] = 32 if dd20_f <= 0.86 else (18 if dd20_f <= 0.90 else (-40 if dd20_f > 0.95 else 0))
    f_qs["prod_sc_dd60"] = 18 if dd60_f <= 0.76 else (10 if dd60_f <= 0.82 else (-15 if dd60_f > 0.92 else 0))
    f_qs["prod_sc_nshape"] = 22 if (zt20_f >= 1 and dd20_f <= 0.86) else (-20 if (zt20_f >= 1 and dd20_f > 0.92) else 0)
    f_qs["prod_sc_pos20"] = 25 if pos20_f <= 0.30 else (12 if pos20_f <= 0.45 else (-35 if pos20_f > 0.75 else 0))
    f_qs["prod_4terms_sum"] = f_qs["prod_sc_dd20"] + f_qs["prod_sc_dd60"] + f_qs["prod_sc_nshape"] + f_qs["prod_sc_pos20"]
    pd.DataFrame([f_qs]).to_csv(W1_OUT / "qingshan_600103_audit.csv", index=False)
    print("600103 audit:", {k: round(v, 4) if isinstance(v, float) else v for k, v in f_qs.items()})


if __name__ == "__main__":
    main()
