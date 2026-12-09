#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""attention_pit_lib.py — Strictly PIT (pit_avail_date <= sig_date <= cutoff) attention & strict-fund loaders."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
ATT_DIR = DATA_DIR / "attention_pit"
HN_PQ = ATT_DIR / "holder_num_pit_2021_2026.parquet"
BT_PQ = ATT_DIR / "block_trade_pit_2021_2026.parquet"
SV_PQ = ATT_DIR / "inst_survey_pit_2021_2026.parquet"
SF_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def _to_days(ser: pd.Series) -> np.ndarray:
    s = pd.to_datetime(ser.astype(str).str[:10], errors="coerce")
    ns = s.to_numpy(dtype="datetime64[ns]").view("int64")
    out = np.where(s.isna().to_numpy(), -999999, ns // 86_400_000_000_000)
    return out.astype(np.int32)


def _read_parquet_retry(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    last_err: Exception | None = None
    for _ in range(5):
        try:
            return pd.read_parquet(path, columns=columns)
        except Exception as e:
            last_err = e
            time.sleep(1.0)
    raise RuntimeError(f"Failed to read {path}: {last_err}")


def attach_holder_num_pit(ds_all: np.ndarray, c6_all: np.ndarray, row_idx: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Strictly PIT (pit_avail_date <= sig_date <= cutoff) shareholder count features."""
    n = len(ds_all)
    out = {
        "hn_chg_pct": np.full(n, np.nan, dtype=np.float32),
        "hn_pre_num": np.full(n, np.nan, dtype=np.float32),
        "hn_days_since": np.full(n, np.nan, dtype=np.float32),
        "hn_consec2_dec": np.zeros(n, dtype=np.int8),
        "hn_consec2_dec2p": np.zeros(n, dtype=np.int8),
        "hn_fresh60_dec5": np.zeros(n, dtype=np.int8),
        "hn_fresh60_dec10": np.zeros(n, dtype=np.int8),
    }
    target_c6 = set(c6_all[row_idx])
    hn = _read_parquet_retry(HN_PQ, ["code6", "pit_avail_date", "end_date", "pre_holder_num", "holder_num_chg_pct"])
    hn["c6"] = hn["code6"].astype(str).str[:6].str.zfill(6)
    hn["av"] = hn["pit_avail_date"].astype(str).str[:10]
    hn["ed"] = hn["end_date"].astype(str).str[:10]
    hn = hn[(hn["av"] <= cutoff) & hn["c6"].isin(target_c6)].sort_values(["c6", "av", "ed"], kind="mergesort")
    hn["av_d"] = _to_days(hn["av"])
    hn["ed_d"] = _to_days(hn["ed"])
    hn["chg"] = pd.to_numeric(hn["holder_num_chg_pct"], errors="coerce").to_numpy(np.float32)
    hn["pre"] = pd.to_numeric(hn["pre_holder_num"], errors="coerce").to_numpy(np.float32)

    by_c = {
        c: (g["av_d"].to_numpy(np.int32), g["ed_d"].to_numpy(np.int32), g["chg"].to_numpy(np.float32), g["pre"].to_numpy(np.float32))
        for c, g in hn.groupby("c6", sort=False)
    }
    sig_d = _to_days(pd.Series(ds_all))
    for i in row_idx:
        rec = by_c.get(c6_all[i])
        if rec is None:
            continue
        av_d, ed_d, chg, pre = rec
        sd = int(sig_d[i])
        k = int(np.searchsorted(av_d, sd, side="right")) - 1
        if k < 0:
            continue
        # Find latest end_date among announcements known on/before sig_date
        sub_ed = ed_d[: k + 1]
        max_ed = int(sub_ed.max())
        # Pick row achieving max_ed (last in sorted order)
        lat_pos = int(np.flatnonzero(sub_ed == max_ed)[-1])
        c0 = float(chg[lat_pos])
        out["hn_chg_pct"][i] = c0
        out["hn_pre_num"][i] = float(pre[lat_pos])
        age = float(sd - int(av_d[lat_pos]))
        out["hn_days_since"][i] = age
        if np.isfinite(c0):
            if age <= 60.0 and c0 <= -5.0:
                out["hn_fresh60_dec5"][i] = 1
            if age <= 60.0 and c0 <= -10.0:
                out["hn_fresh60_dec10"][i] = 1
            # Previous distinct end_date among announcements <= sig_date
            prev_mask = sub_ed < max_ed
            if prev_mask.any():
                p_ed = int(sub_ed[prev_mask].max())
                p_pos = int(np.flatnonzero(sub_ed == p_ed)[-1])
                c1 = float(chg[p_pos])
                if np.isfinite(c1) and float(pre[lat_pos]) >= 100.0 and float(pre[p_pos]) >= 100.0:
                    if c0 < 0.0 and c1 < 0.0:
                        out["hn_consec2_dec"][i] = 1
                    if c0 <= -2.0 and c1 <= -2.0:
                        out["hn_consec2_dec2p"][i] = 1
    return out


def attach_block_trade_pit(
    ds_all: np.ndarray, c6_all: np.ndarray, row_idx: np.ndarray, rfm_yi: np.ndarray, cutoff: str,
) -> dict[str, np.ndarray]:
    """Strictly PIT (pit_avail_date <= sig_date <= cutoff) block-trade institutional buying/discount features."""
    n = len(ds_all)
    out: dict[str, np.ndarray] = {}
    for w in (30, 60):
        out[f"bt_cnt_{w}d"] = np.zeros(n, dtype=np.int16)
        out[f"bt_inst_buy_{w}d"] = np.zeros(n, dtype=np.int8)
        out[f"bt_inst_lowdisc_{w}d"] = np.zeros(n, dtype=np.int8)
        out[f"bt_inst_prem_{w}d"] = np.zeros(n, dtype=np.int8)
        out[f"bt_deepdisc_noinst_{w}d"] = np.zeros(n, dtype=np.int8)
        out[f"bt_inst_sell_{w}d"] = np.zeros(n, dtype=np.int8)
        out[f"bt_inst_amt_yi_{w}d"] = np.zeros(n, dtype=np.float32)
        out[f"bt_inst_rfm_pct_{w}d"] = np.zeros(n, dtype=np.float32)

    target_c6 = set(c6_all[row_idx])
    bt = _read_parquet_retry(
        BT_PQ,
        ["trade_date", "pit_avail_date", "code6", "premium_ratio", "deal_amt_yuan", "is_inst_buyer", "is_inst_seller"],
    )
    bt["c6"] = bt["code6"].astype(str).str[:6].str.zfill(6)
    bt["av"] = bt["pit_avail_date"].astype(str).str[:10]
    bt["td"] = bt["trade_date"].astype(str).str[:10]
    bt = bt[(bt["av"] <= cutoff) & bt["c6"].isin(target_c6)].sort_values(["c6", "av", "td"], kind="mergesort")
    bt["av_d"] = _to_days(bt["av"])
    bt["td_d"] = _to_days(bt["td"])
    bt["prem"] = pd.to_numeric(bt["premium_ratio"], errors="coerce").to_numpy(np.float32)
    bt["amt_yi"] = (pd.to_numeric(bt["deal_amt_yuan"], errors="coerce").fillna(0.0) / 1e8).to_numpy(np.float32)
    bt["ib"] = bt["is_inst_buyer"].fillna(False).to_numpy(bool)
    bt["is_s"] = bt["is_inst_seller"].fillna(False).to_numpy(bool)

    by_c = {
        c: (
            g["av_d"].to_numpy(np.int32), g["td_d"].to_numpy(np.int32),
            g["prem"].to_numpy(np.float32), g["amt_yi"].to_numpy(np.float32),
            g["ib"].to_numpy(bool), g["is_s"].to_numpy(bool),
        )
        for c, g in bt.groupby("c6", sort=False)
    }
    sig_d = _to_days(pd.Series(ds_all))
    for i in row_idx:
        rec = by_c.get(c6_all[i])
        if rec is None:
            continue
        av_d, td_d, prem, amt_yi, ib, is_s = rec
        sd = int(sig_d[i])
        hi = int(np.searchsorted(av_d, sd, side="right"))
        if hi <= 0:
            continue
        # Scan backward within <= 60d window from hi-1 (av_d <= sd)
        td_s = td_d[:hi]
        lo60 = int(np.searchsorted(av_d[:hi], sd - 120, side="left"))  # fast pre-slice bound
        for w in (30, 60):
            m_w = td_s[lo60:] >= (sd - (w - 1))
            if not m_w.any():
                continue
            pr = prem[lo60:hi][m_w]
            am = amt_yi[lo60:hi][m_w]
            bi = ib[lo60:hi][m_w]
            si = is_s[lo60:hi][m_w]
            out[f"bt_cnt_{w}d"][i] = int(len(pr))
            n_ib = int(bi.sum())
            if n_ib > 0:
                out[f"bt_inst_buy_{w}d"][i] = 1
                iamt = float(am[bi].sum())
                out[f"bt_inst_amt_yi_{w}d"][i] = iamt
                rfm_v = float(rfm_yi[i])
                if np.isfinite(rfm_v) and rfm_v >= 1.0:
                    out[f"bt_inst_rfm_pct_{w}d"][i] = iamt / rfm_v * 100.0
                if (bi & np.isfinite(pr) & (pr >= -0.03)).any():
                    out[f"bt_inst_lowdisc_{w}d"][i] = 1
                if (bi & np.isfinite(pr) & (pr >= 0.0)).any():
                    out[f"bt_inst_prem_{w}d"][i] = 1
            elif ((~bi) & np.isfinite(pr) & (pr <= -0.08)).any():
                out[f"bt_deepdisc_noinst_{w}d"][i] = 1
            if si.any():
                out[f"bt_inst_sell_{w}d"][i] = 1
    return out


def inspect_inst_survey_coverage() -> dict[str, Any]:
    sv = _read_parquet_retry(SV_PQ, ["pit_avail_date", "fund_org_cnt"])
    av = sv["pit_avail_date"].astype(str).str[:10]
    ym = pd.to_datetime(av).dt.to_period("M")
    exp_months = set(pd.period_range("2021-01", "2026-11", freq="M"))
    miss = sorted(str(m) for m in (exp_months - set(ym.unique())))
    yr_fund = sv["fund_org_cnt"].notna().groupby(pd.to_datetime(av).dt.year).mean().to_dict()
    return {
        "rows": int(len(sv)), "min_avail": str(av.min()), "max_avail": str(av.max()),
        "missing_months": miss, "is_full_2021_2026": len(miss) == 0,
        "fund_org_nonnull_by_year": {int(k): round(float(v), 3) for k, v in yr_fund.items()},
    }


def attach_inst_survey_pit(
    ds_all: np.ndarray, c6_all: np.ndarray, row_idx: np.ndarray, cutoff: str,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Strictly PIT (pit_avail_date <= sig_date <= cutoff) institutional survey features."""
    n = len(ds_all)
    cov = inspect_inst_survey_coverage()
    out: dict[str, np.ndarray] = {
        "sv_days_since": np.full(n, 9999.0, dtype=np.float32),
    }
    for w in (30, 60, 90):
        out[f"sv_cnt_{w}d"] = np.zeros(n, dtype=np.int16)
        out[f"sv_org_{w}d"] = np.zeros(n, dtype=np.int32)
        out[f"sv_fund_{w}d"] = np.full(n, np.nan, dtype=np.float32)

    target_c6 = set(c6_all[row_idx])
    sv = _read_parquet_retry(SV_PQ, ["code6", "pit_avail_date", "survey_date", "org_cnt", "fund_org_cnt"])
    sv["c6"] = sv["code6"].astype(str).str[:6].str.zfill(6)
    sv["av"] = sv["pit_avail_date"].astype(str).str[:10]
    sv["sd"] = sv["survey_date"].astype(str).str[:10]
    sv = sv[(sv["av"] <= cutoff) & sv["c6"].isin(target_c6)].sort_values(["c6", "av", "sd"], kind="mergesort")
    sv["av_d"] = _to_days(sv["av"])
    sv["sd_d"] = _to_days(sv["sd"])
    sv["org"] = pd.to_numeric(sv["org_cnt"], errors="coerce").fillna(0).to_numpy(np.int32)
    sv["fnd"] = pd.to_numeric(sv["fund_org_cnt"], errors="coerce").to_numpy(np.float32)

    by_c = {
        c: (g["av_d"].to_numpy(np.int32), g["sd_d"].to_numpy(np.int32), g["org"].to_numpy(np.int32), g["fnd"].to_numpy(np.float32))
        for c, g in sv.groupby("c6", sort=False)
    }
    sig_d = _to_days(pd.Series(ds_all))
    for i in row_idx:
        is_26 = str(ds_all[i]) >= "2026-01-01"
        if is_26:
            for w in (30, 60, 90):
                out[f"sv_fund_{w}d"][i] = 0.0
        rec = by_c.get(c6_all[i])
        if rec is None:
            continue
        av_d, sd_d, org, fnd = rec
        sd_i = int(sig_d[i])
        hi = int(np.searchsorted(av_d, sd_i, side="right"))
        if hi <= 0:
            continue
        # Latest survey_date known on/before sig_date
        last_sd = int(sd_d[:hi].max())
        out["sv_days_since"][i] = float(max(0, sd_i - last_sd))
        lo90 = int(np.searchsorted(av_d[:hi], sd_i - 180, side="left"))
        sd_slice = sd_d[lo90:hi]
        org_slice = org[lo90:hi]
        fnd_slice = fnd[lo90:hi]
        for w in (30, 60, 90):
            mw = sd_slice >= (sd_i - (w - 1))
            if not mw.any():
                continue
            out[f"sv_cnt_{w}d"][i] = int(mw.sum())
            out[f"sv_org_{w}d"][i] = int(org_slice[mw].sum())
            if is_26:
                fv = fnd_slice[mw]
                out[f"sv_fund_{w}d"][i] = float(np.nansum(fv))
    return out, cov


def load_strict_fund_cols(ds_all: np.ndarray, c6_all: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Attach strictly zero-reset fund_cnt_strict_pit and top50_pm_curr_yr_cnt from stock_flow_chip_pit."""
    sf = _read_parquet_retry(
        SF_PQ, ["date", "code6", "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt"],
    )
    sf = sf[sf["date"].astype(str) <= cutoff].copy()
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str[:6].str.zfill(6)
    keys = pd.DataFrame({"date": pd.Series(ds_all).astype(str).str[:10], "code6": pd.Series(c6_all).astype(str).str[:6].str.zfill(6)})
    m = keys.merge(sf.drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")
    return {
        "fc_strict": pd.to_numeric(m["fund_cnt_strict_pit"], errors="coerce").fillna(0.0).to_numpy(np.float32),
        "pm_curr_yr": pd.to_numeric(m["top50_pm_curr_yr_cnt"], errors="coerce").fillna(0.0).to_numpy(np.float32),
    }
