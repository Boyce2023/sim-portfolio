#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""pit_universe_lib.py — Strict-PIT universe, SW1/SW2 sector, old-leader, high120 & margin_elig lookups (2018-2026)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ADAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
ADELIST_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
THM_PQ = SIM / "data/local_stock_theme_master.parquet"
MARGIN_PQ = SIM / "data/a_margin_pit_2015_2026.parquet"

SW1_BUCKET: dict[str, str] = {
    "社会服务": "泛消费", "商贸零售": "泛消费", "食品饮料": "泛消费",
    "美容护理": "泛消费", "纺织服饰": "泛消费", "家用电器": "泛消费",
    "轻工制造": "泛消费", "农林牧渔": "泛消费",
    "电子": "科技TMT", "计算机": "科技TMT", "通信": "科技TMT", "传媒": "科技TMT",
    "机械设备": "高端制造", "电力设备": "高端制造", "汽车": "高端制造", "国防军工": "高端制造",
    "医药生物": "医药生物",
    "有色金属": "周期公用", "基础化工": "周期公用", "煤炭": "周期公用",
    "石油石化": "周期公用", "钢铁": "周期公用", "建筑装饰": "周期公用",
    "建筑材料": "周期公用", "公用事业": "周期公用", "交通运输": "周期公用", "环保": "周期公用",
    "房地产": "金融地产", "非银金融": "金融地产", "银行": "金融地产",
}


def bucket_to_super(bk: str) -> str:
    if bk in ("泛消费", "医药生物", "周期公用"):
        return "NonTech_CMC"
    if bk in ("科技TMT", "高端制造"):
        return "Tech_Mfg"
    return "Other"


def _load_sw_lookup() -> tuple[dict[str, list[tuple[str, str, str, str]]], dict[str, tuple[str, str]]]:
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "sw1", "sw2", "start_date", "end_date"])
    sw["c6"] = sw["code"].astype(str).str[:6].str.zfill(6)
    sw["sd"] = pd.to_datetime(sw["start_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("1990-01-01")
    sw["ed"] = pd.to_datetime(sw["end_date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("2099-12-31")
    sw["sw1"] = sw["sw1"].fillna("").astype(str)
    sw["sw2"] = sw["sw2"].fillna("").astype(str)
    sw = sw[sw["sw1"] != ""].sort_values(["c6", "sd"])
    pit_map: dict[str, list[tuple[str, str, str, str]]] = {}
    for r in sw.itertuples(index=False):
        pit_map.setdefault(r.c6, []).append((r.sd, r.ed, r.sw1, r.sw2))

    th = pd.read_parquet(THM_PQ, columns=["code6", "sw1", "sw2"]).drop_duplicates("code6")
    th["code6"] = th["code6"].astype(str).str.zfill(6)
    fb_map = {str(r.code6): (str(r.sw1 or "未分类"), str(r.sw2 or "未分类")) for r in th.itertuples(index=False)}
    return pit_map, fb_map


def lookup_sw_pit(c6: str, sig_date: str, pit_map: dict, fb_map: dict) -> tuple[str, str, str, str]:
    c6 = str(c6).zfill(6)
    recs = pit_map.get(c6)
    sw1, sw2 = "", ""
    if recs:
        for sd, ed, s1, s2 in recs:
            if sd <= sig_date <= ed:
                sw1, sw2 = s1, s2
                break
        if not sw1:
            sw1, sw2 = recs[-1][2], recs[-1][3]
    if not sw1:
        sw1, sw2 = fb_map.get(c6, ("未分类", "未分类"))
    sw1 = sw1 or "未分类"
    sw2 = sw2 or "未分类"
    bk = SW1_BUCKET.get(sw1, "其他")
    return sw1, sw2, bk, bucket_to_super(bk)


def _compute_streak_vec(is_zt: np.ndarray, code_chg: np.ndarray) -> np.ndarray:
    n = len(is_zt)
    out = np.zeros(n, dtype=np.int16)
    cur = 0
    for i in range(n):
        if code_chg[i]:
            cur = 0
        if is_zt[i]:
            cur += 1
        else:
            cur = 0
        out[i] = cur
    return out


def load_full_pit_daily() -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Load 2018-2026 strict-PIT daily A-share panel (active + delisted) with is_zt, streak, adj_high, sw2."""
    sfc_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "lock_top10_pct", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_inst_net_yi", "lhb_lasa_buy_pct",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d", "margin_elig",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=sfc_cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"]) & (sfc["close"] > 0)].copy()

    # Load 2018-01-01..2020-12-31 from a_daily + a_delisted_daily for cold-start lookbacks (3y/500d/high120)
    pre_frames = []
    for p in (ADAILY_PQ, ADELIST_PQ):
        d = pq.read_table(
            p,
            columns=["date", "ticker", "open", "high", "low", "close", "adj_close"],
            filters=[("date", ">=", pd.Timestamp("2018-01-01")), ("date", "<", pd.Timestamp("2021-01-04"))],
        ).to_pandas()
        if not d.empty:
            d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
            suf = d["ticker"].astype(str).str[-3:]
            d = d[suf.isin([".SH", ".SZ"])].copy()
            d["code6"] = d["ticker"].astype(str).str[:6].str.zfill(6)
            d = d[d["code6"].str[:2].isin(["00", "60", "30", "68"])]
            pre_frames.append(d[["date", "code6", "open", "high", "low", "close", "adj_close"]])
    pre = pd.concat(pre_frames, ignore_index=True).sort_values(["code6", "date"]).drop_duplicates(["date", "code6"], keep="first")
    pre = pre[pre["close"] > 0].copy()
    pre["pre_close"] = pre.groupby("code6", sort=False)["close"].shift(1)
    pre["ret"] = np.where(pre["pre_close"] > 0, pre["close"] / pre["pre_close"] - 1.0, 0.0)
    is_20_pre = pre["code6"].str.startswith(("30", "68")) & ((pre["date"] >= "2020-08-24") | pre["code6"].str.startswith("68"))
    lim_pre = np.where(is_20_pre, 0.20, 0.10)
    zt_px = np.round(pre["pre_close"].fillna(0.0) * (1.0 + lim_pre), 2)
    pre["is_zt"] = (pre["pre_close"] > 0) & (pre["close"] >= zt_px - 0.011) & (pre["ret"] >= lim_pre - 0.006)
    pre["is_yizi"] = pre["is_zt"] & (pre["open"] >= zt_px - 0.011) & (pre["low"] >= zt_px - 0.011)
    pre["is_dt"] = False
    pre["is_st"] = False
    pre["mkt"] = np.where(pre["code6"].str.startswith(("30", "68")), "20cm", np.where(pre["code6"].str.startswith("60"), "SH10", "SZ10"))
    pre["streak"] = _compute_streak_vec(pre["is_zt"].to_numpy(bool), (pre["code6"] != pre["code6"].shift(1)).to_numpy(bool))

    # Splice 2018-2020 + 2021-2026
    keep_base = ["date", "code6", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "adj_close", "ret", "is_zt", "is_yizi", "is_dt", "streak"]
    full = pd.concat([pre[keep_base], sfc[keep_base]], ignore_index=True)
    full = full.sort_values(["code6", "date"]).drop_duplicates(["date", "code6"], keep="last").reset_index(drop=True)

    # Re-merge extra SFC columns onto 2021+ rows
    extra_cols = [c for c in sfc_cols if c not in keep_base]
    full = full.merge(sfc[["date", "code6"] + extra_cols], on=["date", "code6"], how="left")
    all_dts = sorted(full["date"].unique().tolist())
    d2i = {d: i for i, d in enumerate(all_dts)}
    full["di"] = full["date"].map(d2i).astype(np.int32)
    return full, all_dts, d2i


def attach_pit_tags_for_pairs(
    full: pd.DataFrame,
    all_dts: list[str],
    pairs: list[tuple[str, str]],
) -> pd.DataFrame:
    """Compute strictly causal PIT tags (SW2, bucket, old_leader, zt60_prior, high120, margin_elig) for (sig_date, code6)."""
    pit_map, fb_map = _load_sw_lookup()
    d2i = {d: i for i, d in enumerate(all_dts)}

    # Ensure rolling price/ZT features exist on full (sorted by code6, di)
    if "close_vs_high120" not in full.columns:
        adj_r = np.where(full["close"] > 0, full["adj_close"] / full["close"], 1.0)
        full["adj_high"] = full["high"].to_numpy(np.float64) * adj_r
        full["adj_open"] = full["open"].to_numpy(np.float64) * adj_r
        g = full.groupby("code6", sort=False)
        hi120 = g["adj_high"].rolling(120, min_periods=20).max().to_numpy(np.float64)
        full["close_vs_high120"] = np.where(hi120 > 0, full["adj_close"].to_numpy(np.float64) / hi120, np.nan)
        full["ret_20d_pit"] = (full["adj_close"] / g["adj_close"].shift(20).clip(lower=1e-6) - 1.0).to_numpy(np.float32)
        zt_int = full["is_zt"].fillna(False).astype(np.int16)
        full["_zt_int"] = zt_int
        g2 = full.groupby("code6", sort=False)
        full["zt_roll60"] = g2["_zt_int"].rolling(60, min_periods=1).sum().to_numpy(np.int16)
        full["zt_roll180"] = g2["_zt_int"].rolling(180, min_periods=1).sum().to_numpy(np.int16)
        full["zt_roll15"] = g2["_zt_int"].rolling(15, min_periods=1).sum().to_numpy(np.int16)
        full["zt_cnt_15_180d"] = (full["zt_roll180"] - full["zt_roll15"]).astype(np.int16)
        full["zt_cnt_20d_pit"] = g2["_zt_int"].rolling(20, min_periods=1).sum().to_numpy(np.int16)

    # Event indices for causal gap lookups (strictly non-ST)
    ns = ~full["is_st"].fillna(False).to_numpy(bool)
    ev_3b = full.loc[ns & (full["streak"] >= 3), ["date", "di", "code6", "streak"]].copy()
    sw_info_3b = [lookup_sw_pit(c, d, pit_map, fb_map) for c, d in zip(ev_3b["code6"], ev_3b["date"])]
    ev_3b["sw2"] = [x[1] for x in sw_info_3b]
    ev_3b = ev_3b[ev_3b["sw2"] != "未分类"].copy()
    sw2_day_max = ev_3b.groupby(["sw2", "di"])["streak"].max().rename("mx").reset_index()
    ev_3b_top = ev_3b.merge(sw2_day_max, on=["sw2", "di"])
    ev_3b_top = ev_3b_top[ev_3b_top["streak"] == ev_3b_top["mx"]]

    code_3b_di = {c: np.sort(g["di"].unique()) for c, g in ev_3b.groupby("code6", sort=False)}
    code_top_di = {c: np.sort(g["di"].unique()) for c, g in ev_3b_top.groupby("code6", sort=False)}
    sw2_3b_di = {s: np.sort(g["di"].unique()) for s, g in ev_3b.groupby("sw2", sort=False)}

    ev_2b = full.loc[ns & (full["streak"] >= 2), ["di", "code6"]]
    code_2b_di = {c: np.sort(g["di"].unique()) for c, g in ev_2b.groupby("code6", sort=False)}

    m_20s = ns & (full["mkt"] == "20cm") & (
        (full["streak"] >= 2) | (full["zt_cnt_20d_pit"] >= 2) | (full["ret_20d_pit"].fillna(0) >= 0.45)
    )
    ev_20s = full.loc[m_20s, ["di", "code6"]]
    code_20s_di = {c: np.sort(g["di"].unique()) for c, g in ev_20s.groupby("code6", sort=False)}

    def _last_gap(amap: dict[str, np.ndarray], key: str, di_v: int, min_gap: int = 15) -> int:
        arr = amap.get(key)
        if arr is None or di_v < 0:
            return 99999
        idx = int(np.searchsorted(arr, di_v - min_gap, side="right")) - 1
        return int(di_v - arr[idx]) if idx >= 0 else 99999

    # Index full by (date, code6) for fast attribute & 1y/3y streak lookup
    u_pairs = sorted({(str(sd)[:10], str(c6).zfill(6)) for sd, c6 in pairs if sd and str(sd)[:4].isdigit() and c6})
    need_codes = {c for _, c in u_pairs}
    sub_f = full[full["code6"].isin(need_codes)].copy()
    stk_arr_by_c: dict[str, tuple[dict[int, int], np.ndarray]] = {}
    row_lu: dict[tuple[str, str], tuple[Any, ...]] = {}
    for c6, g in sub_f.groupby("code6", sort=False):
        dis = g["di"].to_numpy(np.int32)
        stks = g["streak"].to_numpy(np.int16)
        stk_arr_by_c[c6] = ({int(d): i for i, d in enumerate(dis)}, stks)
    for r in sub_f[["date", "code6", "di", "streak", "zt_roll60", "zt_cnt_15_180d", "close_vs_high120", "margin_elig", "ret_20d_pit"]].itertuples(index=False):
        row_lu[(r.date, r.code6)] = (
            int(r.di), int(r.streak), int(r.zt_roll60), int(r.zt_cnt_15_180d),
            float(r.close_vs_high120) if pd.notna(r.close_vs_high120) else np.nan,
            bool(r.margin_elig) if pd.notna(r.margin_elig) else False,
            float(r.ret_20d_pit) if pd.notna(r.ret_20d_pit) else np.nan,
        )

    out_rows = []
    for sd, c6 in u_pairs:
        sw1, sw2, bk, sup = lookup_sw_pit(c6, sd, pit_map, fb_map)
        rec = row_lu.get((sd, c6))
        di_v = rec[0] if rec is not None else d2i.get(sd, -1)
        stk_v = rec[1] if rec is not None else 0
        zr60 = rec[2] if rec is not None else 0
        z15_180 = rec[3] if rec is not None else 0
        cvh120 = rec[4] if rec is not None else np.nan
        mg_el = rec[5] if rec is not None else False
        r20 = rec[6] if rec is not None else np.nan

        g_top = _last_gap(code_top_di, c6, di_v, 15)
        g_3b = _last_gap(code_3b_di, c6, di_v, 15)
        g_sw2 = _last_gap(sw2_3b_di, sw2, di_v, 15) if sw2 != "未分类" else 99999
        g_2b = _last_gap(code_2b_di, c6, di_v, 15)
        g_20s = _last_gap(code_20s_di, c6, di_v, 15)

        ms1y, ms3y = 0, 0
        if c6 in stk_arr_by_c and di_v >= 0:
            dmap_c, sarr_c = stk_arr_by_c[c6]
            pos = dmap_c.get(di_v, -1)
            if pos > stk_v:
                end_p = pos - stk_v
                s1 = sarr_c[max(0, end_p - 250) : end_p]
                s3 = sarr_c[max(0, end_p - 750) : end_p]
                if len(s1):
                    ms1y = int(s1.max())
                if len(s3):
                    ms3y = int(s3.max())

        prior_zt60 = max(0, zr60 - min(stk_v, 60))
        out_rows.append({
            "sig_date": sd, "c6": c6, "sw1": sw1, "sw2": sw2, "bucket": bk, "sector_super": sup,
            "gap_self_top": g_top, "gap_self_3b": g_3b, "gap_sw2_3b": g_sw2, "gap_self_2b": g_2b, "gap_20cm_surge": g_20s,
            "old_sw2_leader_180": bool(15 <= g_top <= 180),
            "old_3b_180": bool(15 <= g_3b <= 180),
            "old_top_500": bool(15 <= g_top <= 500),
            "active_sw2_180": bool(g_sw2 <= 180),
            "old_20cm_wave_180": bool((15 <= g_20s <= 180) or (15 <= g_2b <= 180) or (15 <= g_3b <= 180)),
            "prior_zt_60d": int(prior_zt60),
            "zt_cnt_15_180d": int(z15_180),
            "max_streak_1y_prior": int(ms1y),
            "max_streak_3y_prior": int(ms3y),
            "close_vs_high120": cvh120,
            "margin_elig_pit": bool(mg_el),
            "ret_20d_pit": r20,
        })
    return pd.DataFrame(out_rows)
