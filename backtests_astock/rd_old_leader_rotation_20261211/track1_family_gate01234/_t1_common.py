#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_common.py — Shared constants, D12/PIT loaders, and D15 metrics for Track 1."""
from __future__ import annotations

import json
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
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
MR_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
THEME_PQ = SIM / "data/local_stock_theme_master.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
ADEL_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
ISST_PQ = SIM / "data/a_valuation_isst_pit_2015_2026.parquet"
CB_PQ = SIM / "data/a_concept_business_pit.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
KPL_JL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
ZT_DB = SIM / "data/zt_micro_tape_5y_pit.db"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"

PURE_CONSUME_SW1 = {"社会服务", "商贸零售", "食品饮料", "美容护理", "纺织服饰", "家用电器", "轻工制造", "农林牧渔"}
CMC_SW1 = PURE_CONSUME_SW1 | {
    "医药生物", "有色金属", "基础化工", "煤炭", "石油石化", "钢铁",
    "建筑装饰", "建筑材料", "公用事业", "交通运输", "环保",
}
TECH_MFG_SW1 = {"电子", "计算机", "通信", "传媒", "机械设备", "电力设备", "汽车", "国防军工"}

FEE_80 = 0.0080
FEE_120 = 0.0120


def load_csi300() -> tuple[dict[str, float], dict[str, str], dict[str, float]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
    dts = sorted(px.keys())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    ret = {dts[i]: (px[dts[i]] / px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if px[dts[i - 1]] > 0}
    return px, d2prev, ret


def load_sw_map() -> pd.DataFrame:
    th = pd.read_parquet(THEME_PQ, columns=["code6", "sw1", "sw2"]).copy()
    th["code6"] = th["code6"].astype(str).str.zfill(6)
    th = th.drop_duplicates("code6", keep="first")
    th["sw1"] = th["sw1"].fillna("未分类").astype(str)
    th["sw2"] = th["sw2"].fillna("未分类").astype(str)
    return th


def load_pre21_panel() -> pd.DataFrame:
    """Strictly <= 2020-12-31 warmup panel from a_daily + a_delisted + isST (zero future leakage)."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    flt = (ds.field("date") >= pd.Timestamp("2018-11-01")) & (ds.field("date") <= pd.Timestamp("2020-12-31"))
    a1 = ds.dataset(AD_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
    a1["dl"] = 0
    parts = [a1]
    if ADEL_PQ.exists():
        a2 = ds.dataset(ADEL_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
        if not a2.empty:
            a2["dl"] = 1
            parts.append(a2)
    raw = pd.concat(parts, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw["code6"] = raw["ticker"].astype(str).str[:6]
    raw = raw[
        raw["ticker"].str.endswith((".SH", ".SZ"))
        & raw["code6"].str.startswith(("00", "30", "60", "688", "689"))
        & (raw["close"] > 0)
    ].copy()
    raw = raw.sort_values(["code6", "date", "dl"], kind="mergesort").drop_duplicates(["date", "code6"], keep="first")

    isst = ds.dataset(ISST_PQ).scanner(
        columns=["date", "code", "isST"],
        filter=(ds.field("date") >= "2018-11-01") & (ds.field("date") <= "2020-12-31"),
    ).to_table().to_pandas()
    isst["date"] = pd.to_datetime(isst["date"]).dt.strftime("%Y-%m-%d")
    isst["code6"] = isst["code"].astype(str).str.zfill(6)
    raw = raw.merge(isst[["date", "code6", "isST"]].drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")
    raw["is_st"] = raw["isST"].fillna(False).astype(bool)
    raw = raw.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    raw["ac"] = np.where(raw["adj_close"].fillna(0) > 0, raw["adj_close"].astype(float), raw["close"].astype(float))
    raw["adj_high"] = np.where(raw["close"] > 0, raw["high"].astype(float) * (raw["ac"] / raw["close"].astype(float)), raw["ac"])
    raw["pre_close"] = raw.groupby("code6", sort=False)["close"].shift(1)
    is_star = raw["code6"].str.startswith(("688", "689"))
    is_cyb = raw["code6"].str.startswith("30") & (raw["date"] >= "2020-08-24")
    lim = np.where(is_star | is_cyb, 0.20, 0.10)
    zt_px = np.floor(raw["pre_close"].fillna(0) * (1.0 + lim) * 100.0 + 0.5 + 1e-9) / 100.0
    raw["tr_ok"] = (raw["volume"].fillna(0) > 0) & (raw["open"].fillna(0) > 0)
    raw["listed_days"] = raw.groupby("code6", sort=False)["tr_ok"].cumsum().astype(int)
    raw["is_zt"] = (
        (~raw["is_st"]) & raw["tr_ok"] & (raw["listed_days"] > 20) & (raw["pre_close"].fillna(0) > 0)
        & (raw["close"] >= zt_px - 1e-4) & (raw["close"] >= raw["high"] - 1e-4)
    )
    stk = np.zeros(len(raw), dtype=np.int32)
    c_arr, z_arr = raw["code6"].to_numpy(), raw["is_zt"].to_numpy(bool)
    prev_c, cur = "", 0
    for i in range(len(raw)):
        if c_arr[i] != prev_c:
            prev_c, cur = c_arr[i], 0
        cur = (cur + 1) if z_arr[i] else 0
        stk[i] = cur
    raw["streak"] = stk
    raw["adj_close"] = raw["ac"]
    return raw[["date", "code6", "is_st", "listed_days", "is_zt", "streak", "adj_close", "adj_high"]].copy()


def load_sfc_panel(extra_cols: list[str] | None = None) -> pd.DataFrame:
    base_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
    ]
    cols = list(dict.fromkeys(base_cols + (extra_cols or [])))
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"])]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["close"] > 0].sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["date", "code6"], keep="first")
    df = df.reset_index(drop=True)
    df["adj_high"] = np.where(df["close"] > 0, df["high"].astype(float) * (df["adj_close"].astype(float) / df["close"].astype(float)), df["adj_close"].astype(float))
    return df


def d15_eval_full(
    df: pd.DataFrame,
    c300: dict[str, float],
    d2prev: dict[str, str],
    label: str,
    rank_col: str = "t1_amt_yi",
    ret_col: str = "net_ret_080",
    ret120_col: str = "net_ret_120",
) -> dict[str, Any]:
    """D15-compliant metrics: DEW, single-slot compound, WR, PLR, HS300 net excess, and 120bps."""
    if df.empty:
        return {"label": label, "n_raw": 0, "days": 0, "n_slot": 0, "dew_avg%": np.nan, "nav80x": 1.0, "nav120x": 1.0}
    r80 = df[ret_col].to_numpy(float)
    r120 = df[ret120_col].to_numpy(float) if ret120_col in df.columns else ((1.0 + r80) / 0.992 * 0.988 - 1.0)
    g_day = df.groupby("buy_date")[ret_col].mean() * 100.0
    g_day120 = pd.Series(r120, index=df.index).groupby(df["buy_date"]).mean() * 100.0

    top1 = df.sort_values(["buy_date", rank_col], ascending=[True, False], kind="mergesort").drop_duplicates("buy_date", keep="first")
    taken, cur_ed = [], ""
    for r in top1.itertuples(index=False):
        if not cur_ed or str(r.buy_date) > cur_ed:
            taken.append(r)
            cur_ed = str(r.exit_date)[:10]
    tdf = pd.DataFrame(taken)
    rs = tdf[ret_col].to_numpy(float)
    rs120 = tdf[ret120_col].to_numpy(float) if ret120_col in tdf.columns else ((1.0 + rs) / 0.992 * 0.988 - 1.0)
    nav80 = float(np.prod(1.0 + rs))
    nav120 = float(np.prod(1.0 + rs120))

    lo_d, hi_d = str(tdf["buy_date"].min()), str(tdf["exit_date"].max())
    dts = sorted(d for d in c300 if lo_d <= d <= hi_d)
    p0 = d2prev.get(dts[0], dts[0]) if dts else ""
    c3 = (c300[dts[-1]] / c300[p0]) if (len(dts) >= 2 and p0 in c300 and c300[p0] > 0) else 1.0

    w, l = r80[r80 > 0], r80[r80 <= 0]
    plr_raw = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else (99.0 if len(w) else 0.0)
    ws, ls = rs[rs > 0], rs[rs <= 0]
    plr_slot = float(ws.mean() / abs(ls.mean())) if len(ws) and len(ls) and ls.mean() != 0 else (99.0 if len(ws) else 0.0)
    eq = np.cumprod(1.0 + rs)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0) if len(eq) else 0.0

    return {
        "label": label,
        "n_raw": int(len(df)),
        "days": int(len(g_day)),
        "raw_wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "raw_avg%": round(float(r80.mean() * 100.0), 2),
        "raw_plr": round(plr_raw, 2),
        "dew_avg%": round(float(g_day.mean()), 2),
        "dew_120%": round(float(g_day120.mean()), 2),
        "dew_wr%": round(float((g_day > 0).mean() * 100.0), 1),
        "bl5%": round(float((r80 <= -0.05).mean() * 100.0), 1),
        "b_zt%": round(float(df["b_zt"].mean() * 100.0), 1) if "b_zt" in df.columns else np.nan,
        "n_slot": int(len(tdf)),
        "slot_wr%": round(float((rs > 0).mean() * 100.0), 1),
        "slot_plr": round(plr_slot, 2),
        "slot_avg%": round(float(rs.mean() * 100.0), 2),
        "nav80x": round(nav80, 3),
        "nav120x": round(nav120, 3),
        "mdd80%": round(mdd, 2),
        "c300x": round(c3, 3),
        "ex300_net_pp": round((nav80 - c3) * 100.0, 1),
        "ex300_ratio": round(nav80 / max(c3, 1e-6), 3),
    }
