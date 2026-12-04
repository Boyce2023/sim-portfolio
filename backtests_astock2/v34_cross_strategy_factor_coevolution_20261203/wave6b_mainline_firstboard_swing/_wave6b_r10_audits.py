#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave6b_r10_audits.py — Truncation zero-drift, overlap, and raw a_daily/a_delisted_daily <1e-6 audit."""
from __future__ import annotations

import gc, sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from _wave6b_common import CACHE_DIR, COEV_DIR, DATA_DIR, IS_LO, STOCK_PQ, calc_fee_rates
from _wave6b_scorecard import compute_wave6b_scorecard
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b

assert "yfinance" not in sys.modules, "D12 VIOLATION"

RAW_ADAILY = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
RAW_DELIST = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"


def audit_2024_truncation(frz: dict[str, Any], pool_full: pd.DataFrame, res_full: dict[str, Any]) -> dict[str, Any]:
    """End-to-end physical 2024-12-31 truncation zero-drift verification."""
    p_tr = pd.read_parquet(CACHE_DIR / "pool_trunc2024.parquet")
    f_tr = pd.read_parquet(CACHE_DIR / "fwd_trunc2024.parquet")
    c_tr = pd.read_parquet(CACHE_DIR / "cal_trunc2024.parquet")
    p_tr["_sc"] = compute_wave6b_scorecard(p_tr, frz["params"])
    oc_tr = precompute_swing_outcomes(p_tr, f_tr, frz["buy_mode"], frz["exit_cfg"])
    r_tr = run_single_slot_wave6b(p_tr, f_tr, oc_tr, c_tr, "_sc", frz["min_score"], "_sc", np.ones(len(p_tr), bool), IS_LO, "2024-12-31", rt_bps=30.0)

    ref_s = pool_full[pool_full["sig_date"].astype(str) <= "2024-12-27"][["sig_date", "code6", "_sc"]].merge(
        p_tr[["sig_date", "code6", "_sc"]], on=["sig_date", "code6"], suffixes=("_f", "_t")
    )
    max_sc_diff = float(np.max(np.abs(ref_s["_sc_f"].to_numpy(float) - ref_s["_sc_t"].to_numpy(float))))

    m_f = res_full["dates"] <= "2024-12-31"
    dr_f = res_full["daily_ret"][m_f]
    dr_t = r_tr["daily_ret"]
    tr_f_end = res_full["trades"][res_full["trades"]["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    tr_t_end = r_tr["trades"][r_tr["trades"]["exit_date"] <= "2024-12-31"].reset_index(drop=True)
    exact_tr = (len(tr_f_end) == len(tr_t_end)) and (tr_f_end["code"].tolist() == tr_t_end["code"].tolist()) and (tr_f_end["entry_date"].tolist() == tr_t_end["entry_date"].tolist())
    last_ex = str(tr_t_end["exit_date"].iloc[-1]) if not tr_t_end.empty else "2024-12-31"
    m_done = r_tr["dates"] <= last_ex
    max_dr_diff = float(np.max(np.abs(dr_f[: len(dr_t)][m_done] - dr_t[m_done])))
    assert max_sc_diff == 0.0, f"Trunc score drift: {max_sc_diff}"
    assert max_dr_diff < 1e-12, f"Trunc daily_ret drift: {max_dr_diff}"
    assert exact_tr, "Trunc trades mismatch!"
    del p_tr, f_tr, c_tr; gc.collect()
    return {"n_rows_checked": int(len(ref_s)), "n_trades_2024": int(len(tr_t_end)), "max_score_diff": max_sc_diff, "max_daily_ret_diff": max_dr_diff, "exact_trades_match": exact_tr}


def compute_overlap_metrics(tr_w6b: pd.DataFrame, res_w6b: dict[str, Any]) -> dict[str, Any]:
    p1_path = COEV_DIR / "wave5_single_relaxed_merged_strict/trades_best_clean.csv"
    cm_path = COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity/trades_20cm_best.csv"
    out = {}
    w_held = {str(d) for d, f in zip(res_w6b["dates"], res_w6b["held_frac"]) if f > 0.5}
    for lbl, pth in [("V3.4_P1", p1_path), ("CM20_W4B", cm_path)]:
        if not pth.exists():
            continue
        ref = pd.read_csv(pth)
        c_col = "code" if "code" in ref.columns else "ticker"
        ref["c6"] = ref[c_col].astype(str).str[:6].str.zfill(6)
        w_pairs = set(zip(tr_w6b["entry_date"].astype(str), tr_w6b["code"].astype(str).str[:6].str.zfill(6)))
        r_pairs = set(zip(ref["entry_date"].astype(str), ref["c6"]))
        exact_ent = len(w_pairs & r_pairs)
        near_2d = sum(1 for d_w, c_w in w_pairs if any(c_w == c_r and abs((pd.Timestamp(d_w) - pd.Timestamp(d_r)).days) <= 2 for d_r, c_r in r_pairs))
        iv_ov = 0
        for row in tr_w6b.itertuples(index=False):
            sub_r = ref[ref["c6"] == str(row.code)[:6].zfill(6)]
            if any(max(str(row.entry_date), str(rr.entry_date)) <= min(str(row.exit_date), str(rr.exit_date)) for rr in sub_r.itertuples(index=False)):
                iv_ov += 1
        r_held = {d.strftime("%Y-%m-%d") for rr in ref.itertuples(index=False) for d in pd.bdate_range(str(rr.entry_date), str(rr.exit_date))}
        out[lbl] = {
            "ref_n": int(len(ref)), "w6b_n": int(len(tr_w6b)),
            "exact_entry_code_overlap": int(exact_ent), "near_2d_code_overlap": int(near_2d),
            "interval_code_overlap": int(iv_ov), "interval_overlap_pct": round(iv_ov / max(len(tr_w6b), 1) * 100.0, 2),
            "active_day_overlap_pct": round(len(w_held & r_held) / max(len(w_held), 1) * 100.0, 2),
        }
    return out


def audit_trades_against_raw_parquet(tr: pd.DataFrame, label: str = "standalone") -> dict[str, Any]:
    """Verify every trade's entry/exit prices and physical constraints against raw a_daily + a_delisted_daily + Table 1."""
    if tr.empty:
        return {"label": label, "n_trades": 0, "max_rel_px_err": 0.0, "max_ret_err": 0.0, "same_day_swaps": 0}
    tr = tr.copy()
    tr["code"] = tr["code"].astype(str).str[:6].str.zfill(6)
    sd_col = "sig_date" if "sig_date" in tr.columns else "signal_date"
    pin_col = "p_in" if "p_in" in tr.columns else "entry_adj_px"
    pex_col = "p_ex" if "p_ex" in tr.columns else "exit_adj_px"

    need_tk = sorted(set(tr["ticker"].astype(str)))
    need_c6 = sorted(set(tr["code"].astype(str)))
    need_dt = sorted(set(tr[sd_col].astype(str)) | set(tr["entry_date"].astype(str)) | set(tr["exit_date"].astype(str)))
    cols_px = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    parts = [ds.dataset(RAW_ADAILY).scanner(columns=cols_px, filter=ds.field("ticker").isin(need_tk) & (ds.field("date") <= pd.Timestamp("2026-12-02"))).to_table().to_pandas()]
    parts[0]["dl"] = 0
    if RAW_DELIST.exists():
        rd = ds.dataset(RAW_DELIST).scanner(columns=cols_px, filter=ds.field("ticker").isin(need_tk) & (ds.field("date") <= pd.Timestamp("2026-12-02"))).to_table().to_pandas()
        if not rd.empty:
            rd["dl"] = 1; parts.append(rd)
    raw = pd.concat(parts, ignore_index=True)
    raw["dt"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw.sort_values(["ticker", "dt", "dl"], kind="mergesort").drop_duplicates(["ticker", "dt"], keep="first").reset_index(drop=True)
    raw["adj_u"] = np.where(raw["adj_close"].notna() & (raw["adj_close"] > 0), raw["adj_close"], raw["close"])
    raw["adj_open"] = raw["open"] * (raw["adj_u"] / raw["close"])
    raw["prev_adj_close"] = raw.groupby("ticker")["adj_u"].shift(1)
    px_map = {(str(r.ticker), str(r.dt)): (float(r.adj_open), float(r.adj_u), float(r.high), float(r.low), float(r.prev_adj_close) if pd.notna(r.prev_adj_close) else np.nan, float(r.volume or 0.0)) for r in raw.itertuples(index=False)}
    del raw, parts

    t1 = ds.dataset(STOCK_PQ).scanner(columns=["date", "code6", "is_st", "is_yizi"], filter=ds.field("code6").isin(need_c6) & ds.field("date").isin(need_dt)).to_table().to_pandas()
    t1_map = {(str(r.code6).zfill(6), str(r.date)[:10]): (bool(r.is_st), bool(r.is_yizi)) for r in t1.itertuples(index=False)}
    del t1; gc.collect()

    c_buy, c_sell = calc_fee_rates(30.0, fee_mode="fusion")
    max_px_err, max_ret_err = 0.0, 0.0
    viol = {"st": 0, "susp": 0, "yizi_buy": 0, "dt_sell": 0, "same_day": 0}
    prev_ex = ""
    for r in tr.itertuples(index=False):
        tk, c6, sd, ed, xd = str(r.ticker), str(r.code), str(getattr(r, sd_col)), str(r.entry_date), str(r.exit_date)
        if prev_ex and ed <= prev_ex:
            viol["same_day"] += 1
        prev_ex = xd
        pe, px = px_map.get((tk, ed)), px_map.get((tk, xd))
        if pe is None or px is None or pe[5] <= 0 or px[5] <= 0:
            viol["susp"] += 1; continue
        r_in = pe[0]
        r_ex = px[1] if str(r.exit_reason) == "HOLDING_OPEN_EOD" else px[0]
        r_ret = (r_ex * (1.0 - c_sell)) / (r_in * (1.0 + c_buy)) - 1.0
        max_px_err = max(max_px_err, abs(r_in - float(getattr(r, pin_col))) / max(r_in, 1e-9), abs(r_ex - float(getattr(r, pex_col))) / max(r_ex, 1e-9))
        max_ret_err = max(max_ret_err, abs(r_ret - float(r.ret)))
        ts, te = t1_map.get((c6, sd)), t1_map.get((c6, ed))
        if (ts and ts[0]) or (te and te[0]):
            viol["st"] += 1
        if te and te[1]:
            viol["yizi_buy"] += 1
        lim = 0.20 if c6.startswith(("30", "688", "689")) else 0.10
        if str(r.exit_reason) != "HOLDING_OPEN_EOD" and np.isfinite(px[4]) and px[4] > 0:
            if abs(px[2] - px[3]) <= 1e-4 and (px[0] / px[4] - 1.0) <= -(lim - 0.005):
                viol["dt_sell"] += 1
    assert max_px_err < 1e-6 and max_ret_err < 1e-6 and sum(viol.values()) == 0, f"Raw audit fail {label}: err={max_px_err}/{max_ret_err}, {viol}"
    return {"label": label, "n_trades": int(len(tr)), "max_rel_px_err": max_px_err, "max_ret_err": max_ret_err, **viol}
