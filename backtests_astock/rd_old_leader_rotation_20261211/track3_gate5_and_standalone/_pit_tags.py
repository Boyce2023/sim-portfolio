#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_pit_tags.py — Strict PIT (T-1) sector, old-leader, fresh-face & overhead-trapped tags."""
from __future__ import annotations

import os
import sys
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
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
SW_PIT_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"

sys.path.insert(0, str(SIM / "backtests_astock/astock_beta_v1/common"))
from build_common_base import SW2014_P4  # noqa: E402

SW1_BUCKET = {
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


def load_sw_pit_intervals() -> dict[str, list[tuple[str, str, str, str]]]:
    """Load strictly PIT SW1/SW2 intervals per code6 with SW2014_P4 pre-2021 fallback."""
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "industry_code", "sw1", "sw2", "start_date", "end_date"])
    p4_1 = {k: v[0] for k, v in SW2014_P4.items()}
    p4_2 = {k: v[1] for k, v in SW2014_P4.items()}
    ic4 = sw["industry_code"].astype(str).str.strip().str[:4]
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["sw1_f"] = sw["sw1"].where(sw["sw1"].notna() & (sw["sw1"].astype(str).str.strip() != ""), ic4.map(p4_1)).fillna("未分类")
    sw["sw2_f"] = sw["sw2"].where(sw["sw2"].notna() & (sw["sw2"].astype(str).str.strip() != ""), ic4.map(p4_2)).fillna("未分类")
    sw["sd"] = sw["start_date"].fillna("1990-01-01").astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    mp: dict[str, list[tuple[str, str, str, str]]] = {}
    for r in sw.itertuples(index=False):
        mp.setdefault(r.c6, []).append((r.sd, r.ed, str(r.sw1_f), str(r.sw2_f)))
    for c6 in mp:
        mp[c6].sort(key=lambda x: x[0])
    return mp


def attach_sw_pit_vec(dates: pd.Series, codes: pd.Series, iv_map: dict) -> tuple[np.ndarray, np.ndarray]:
    """Attach strictly causal PIT (sw1, sw2) matching sd <= date <= ed."""
    sw1_out, sw2_out = [], []
    for d, c in zip(dates.astype(str).str[:10], codes.astype(str).str.zfill(6)):
        hit = ("未分类", "未分类")
        for sd, ed, s1, s2 in iv_map.get(c, ()):
            if sd <= d <= ed:
                hit = (s1, s2)
                break
        sw1_out.append(hit[0])
        sw2_out.append(hit[1])
    return np.array(sw1_out, dtype=object), np.array(sw2_out, dtype=object)


def _last_gap(arr: np.ndarray | None, di_val: int, min_gap: int) -> int:
    if arr is None or len(arr) == 0:
        return 99999
    idx = int(np.searchsorted(arr, di_val - min_gap, side="right")) - 1
    return int(di_val - arr[idx]) if idx >= 0 else 99999


def attach_sw_pit_fast(df: pd.DataFrame, date_col: str = "date", code_col: str = "code6") -> pd.DataFrame:
    """Fast strictly-PIT SW1/SW2 attachment (sd <= date <= ed, zero lookahead)."""
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "industry_code", "sw1", "sw2", "start_date", "end_date"])
    p4_1 = {k: v[0] for k, v in SW2014_P4.items()}
    p4_2 = {k: v[1] for k, v in SW2014_P4.items()}
    ic4 = sw["industry_code"].astype(str).str.strip().str[:4]
    sw["code6"] = sw["code"].astype(str).str.zfill(6)
    sw["sw1_f"] = sw["sw1"].where(sw["sw1"].notna() & (sw["sw1"].astype(str).str.strip() != ""), ic4.map(p4_1)).fillna("未分类")
    sw["sw2_f"] = sw["sw2"].where(sw["sw2"].notna() & (sw["sw2"].astype(str).str.strip() != ""), ic4.map(p4_2)).fillna("未分类")
    sw["sd"] = sw["start_date"].fillna("1990-01-01").astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]

    # Fast join: merge unique (date, code6) pairs against sw intervals (avg 2.2 intervals/stock)
    uniq = df[[date_col, code_col]].drop_duplicates().copy()
    uniq["_dt"] = uniq[date_col].astype(str).str[:10]
    uniq["_c6"] = uniq[code_col].astype(str).str.zfill(6)
    m = uniq.merge(sw[["code6", "sd", "ed", "sw1_f", "sw2_f"]], left_on="_c6", right_on="code6", how="left")
    ok = (m["sd"] <= m["_dt"]) & (m["_dt"] <= m["ed"])
    matched = m.loc[ok, ["_dt", "_c6", "sw1_f", "sw2_f"]].drop_duplicates(["_dt", "_c6"], keep="last")
    out = df.copy()
    out["_dt"] = out[date_col].astype(str).str[:10]
    out["_c6"] = out[code_col].astype(str).str.zfill(6)
    out = out.merge(matched, on=["_dt", "_c6"], how="left")
    out["sw1"] = out["sw1_f"].fillna("未分类")
    out["sw2"] = out["sw2_f"].fillna("未分类")
    out["bucket"] = out["sw1"].map(SW1_BUCKET).fillna("其他")
    return out.drop(columns=["_dt", "_c6", "sw1_f", "sw2_f"])


def build_sfc_pit_master() -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Load non-BSE SFC_PQ, attach PIT SW1/SW2, causal high120/60 & build gap lookup maps."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low",
        "close", "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_60d", "margin_elig",
    ]
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("mkt", "!=", "30cm")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["close"] > 0].sort_values(["code6", "date"], kind="mergesort")
    df = df.drop_duplicates(["date", "code6"], keep="first").reset_index(drop=True)
    df = attach_sw_pit_fast(df, "date", "code6")
    dates = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(dates)}
    df["di"] = df["date"].map(d2i).astype(np.int32)

    adj_r = np.where(df["close"] > 0, df["adj_close"] / df["close"], 1.0)
    df["adj_open"] = df["open"] * adj_r
    df["adj_high"] = df["high"] * adj_r
    g = df.groupby("code6", sort=False)
    df["high120"] = g["adj_high"].transform(lambda s: s.rolling(120, min_periods=1).max())
    df["high60"] = g["adj_high"].transform(lambda s: s.rolling(60, min_periods=1).max())
    df["close_to_h120"] = np.where(df["high120"] > 0, df["adj_close"] / df["high120"], np.nan)
    df["close_to_h60"] = np.where(df["high60"] > 0, df["adj_close"] / df["high60"], np.nan)

    # Event arrays per code6 and sw2 (non-ST)
    non_st = (~df["is_st"].fillna(False)) & (df["sw2"] != "未分类")
    is_10 = df["mkt"].isin(["SH10", "SZ10"])
    zt3 = df[non_st & is_10 & (df["streak"] >= 3)][["code6", "sw2", "di", "streak"]].copy()
    sw2_day_max = zt3.groupby(["sw2", "di"])["streak"].max().rename("sw2_max_s").reset_index()
    zt3m = zt3.merge(sw2_day_max, on=["sw2", "di"])
    zt3_top = zt3m[zt3m["streak"] == zt3m["sw2_max_s"]]

    zt2_any = df[(~df["is_st"].fillna(False)) & (df["streak"] >= 2)][["code6", "di"]]
    zt20_1b = df[(~df["is_st"].fillna(False)) & (df["mkt"] == "20cm") & df["is_zt"].fillna(False)][["code6", "di"]]
    zt2_plus_20 = pd.concat([zt2_any, zt20_1b], ignore_index=True)

    sw2_daily = df[non_st & is_10 & df["is_zt"].fillna(False)].groupby(["di", "sw2"]).agg(
        sw2_zt_cnt=("code6", "size"),
        sw2_live_max_s=("streak", "max"),
    )
    sw2_live_map = {(int(k[0]), str(k[1])): (int(r.sw2_zt_cnt), int(r.sw2_live_max_s)) for k, r in sw2_daily.iterrows()}

    maps = {
        "d2i": d2i,
        "code_3b_di": {c: np.sort(x["di"].unique()) for c, x in zt3.groupby("code6")},
        "code_top_di": {c: np.sort(x["di"].unique()) for c, x in zt3_top.groupby("code6")},
        "sw2_3b_di": {s: np.sort(x["di"].unique()) for s, x in zt3.groupby("sw2")},
        "code_2b_di": {c: np.sort(x["di"].unique()) for c, x in zt2_any.groupby("code6")},
        "code_2b20_di": {c: np.sort(x["di"].unique()) for c, x in zt2_plus_20.groupby("code6")},
        "sw2_live_map": sw2_live_map,
    }
    return df, dates, maps


def query_pit_tags_for_pairs(
    df_in: pd.DataFrame, sfc_df: pd.DataFrame, maps: dict[str, Any],
    sig_col: str = "sig_date", code_col: str = "code6",
) -> pd.DataFrame:
    """Attach all strictly-PIT (T-1) leader/fresh/trapped tags onto df_in by (sig_date, code6)."""
    if "buy_date" in df_in.columns:
        sd_s = df_in[sig_col].astype(str).str[:10]
        bd_s = df_in["buy_date"].astype(str).str[:10]
        bad = (sd_s != "") & (sd_s >= bd_s)
        assert not bad.any(), f"PIT LEAK in query_pit_tags: {df_in.loc[bad, ['buy_date', sig_col]].head()}"

    pairs = df_in[[sig_col, code_col]].copy()
    pairs["_sd"] = pairs[sig_col].astype(str).str[:10]
    pairs["_c6"] = pairs[code_col].astype(str).str.zfill(6)
    uniq = pairs[["_sd", "_c6"]].drop_duplicates().reset_index(drop=True)

    sfc_sub = sfc_df[["date", "code6", "sw1", "sw2", "bucket", "di", "close_to_h120", "close_to_h60"]].rename(
        columns={"date": "_sd", "code6": "_c6"}
    )
    m = uniq.merge(sfc_sub, on=["_sd", "_c6"], how="left")
    d2i = maps["d2i"]
    m_di = [int(d2i[d]) if d in d2i else -1 for d in m["_sd"]]
    c_top, c_3b, s_3b = maps["code_top_di"], maps["code_3b_di"], maps["sw2_3b_di"]
    c_2b, c_2b20, live_m = maps["code_2b_di"], maps["code_2b20_di"], maps["sw2_live_map"]

    g_top, g_3b, g_2b, g_2b20, g_sw15, g_sw0, zt_cnt, max_s = [], [], [], [], [], [], [], []
    for d_i, c6, s2 in zip(m_di, m["_c6"], m["sw2"].fillna("未分类")):
        if d_i < 0 or "|" in c6:
            g_top.append(99999); g_3b.append(99999); g_2b.append(99999); g_2b20.append(99999)
            g_sw15.append(99999); g_sw0.append(99999); zt_cnt.append(0); max_s.append(0)
            continue
        g_top.append(_last_gap(c_top.get(c6), d_i, 15))
        g_3b.append(_last_gap(c_3b.get(c6), d_i, 15))
        g_2b.append(_last_gap(c_2b.get(c6), d_i, 15))
        g_2b20.append(_last_gap(c_2b20.get(c6), d_i, 15))
        g_sw15.append(_last_gap(s_3b.get(s2), d_i, 15) if s2 != "未分类" else 99999)
        g_sw0.append(_last_gap(s_3b.get(s2), d_i, 0) if s2 != "未分类" else 99999)
        lv = live_m.get((d_i, str(s2)), (0, 0)) if s2 != "未分类" else (0, 0)
        zt_cnt.append(lv[0]); max_s.append(lv[1])

    m["sw1"] = m["sw1"].fillna("未分类")
    m["sw2"] = m["sw2"].fillna("未分类")
    m["bucket"] = m["bucket"].fillna("其他")
    m["gap_self_top"] = np.array(g_top, dtype=int)
    m["gap_self_3b"] = np.array(g_3b, dtype=int)
    m["gap_self_2b"] = np.array(g_2b, dtype=int)
    m["gap_self_2b20"] = np.array(g_2b20, dtype=int)
    m["gap_sw2_3b_15"] = np.array(g_sw15, dtype=int)
    m["gap_sw2_3b_0"] = np.array(g_sw0, dtype=int)
    m["sw2_zt_cnt"] = np.array(zt_cnt, dtype=int)
    m["sw2_live_max_s"] = np.array(max_s, dtype=int)

    is_pc = (m["bucket"] == "泛消费")
    is_cmc = m["bucket"].isin(["泛消费", "医药生物", "周期公用"])
    is_tm = m["bucket"].isin(["科技TMT", "高端制造"])
    m["is_pure_consume"] = is_pc
    m["is_cmc"] = is_cmc
    m["is_tech_mfg"] = is_tm
    m["old_sw2_top_15_180"] = (m["gap_self_top"] >= 15) & (m["gap_self_top"] <= 180)
    m["old_sw2_top_15_60"] = (m["gap_self_top"] >= 15) & (m["gap_self_top"] <= 60)
    m["all_sw2_old_15_180"] = m["old_sw2_top_15_180"]
    m["pure_consume_old_15_180"] = m["old_sw2_top_15_180"] & is_pc
    m["cmc_old_15_180"] = m["old_sw2_top_15_180"] & is_cmc
    m["tech_mfg_old_15_180"] = m["old_sw2_top_15_180"] & is_tm
    m["fresh_in_active_sw2"] = (m["gap_sw2_3b_15"] >= 15) & (m["gap_sw2_3b_15"] <= 180) & (m["gap_self_3b"] > 180)
    m["fresh_in_live_sw2"] = ((m["sw2_live_max_s"] >= 3) | (m["gap_sw2_3b_0"] <= 180)) & (m["gap_self_3b"] > 180)
    m["overhead_trapped_old"] = (m["gap_self_2b"] >= 15) & (m["gap_self_2b"] <= 120) & (m["close_to_h120"].fillna(1.0) <= 0.85)
    m["overhead_trapped_old_inc20"] = (m["gap_self_2b20"] >= 15) & (m["gap_self_2b20"] <= 120) & (m["close_to_h120"].fillna(1.0) <= 0.85)

    keep_cols = [c for c in m.columns if c not in ("di",)]
    res = pairs[["_sd", "_c6"]].merge(m[keep_cols], on=["_sd", "_c6"], how="left")
    res.index = df_in.index
    return res.drop(columns=["_sd", "_c6"])
