#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_build_clean_panel.py
==========================
Builds the 100% strictly PIT (zero-lookahead) master dataset for:
  「独立20cm + 多波次主线共振」专项精细拆分开发

Outputs inside _cache/:
  - master_full.parquet (2021-01-01 .. 2026-12-02)
  - master_trunc2024.parquet (2021-01-01 .. 2024-12-31, physical truncation build)
  - fwd_paths_full.pkl (exact D0..D20 OHLCV trajectories per (sig_date, code6))
  - fwd_paths_trunc2024.pkl
  - market_daily_pit.parquet (strictly PIT market-level & index features <= T0)
  - five_board_trades_full.parquet (2021-2026 独立五板 trades: SZ-avoid-letter & All-10cm)

Iron laws:
  - ZERO yfinance (D12).
  - SQLite opened strictly ?mode=ro + uri=True (if accessed).
  - Thread env vars locked to 1 at script top.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import json
import math
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RES_DIR = SIM / "backtests_astock/rd_money_info_mainline_resonance_20261203"
if str(RES_DIR) not in sys.path:
    sys.path.insert(0, str(RES_DIR))

import step2_scorecard_and_ablation as s2  # noqa: E402

TABLE1_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
TABLE2_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
LHB_BUY_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_SELL_PQ = SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
SEVERE_HIS = SIM / "data/kpl/severe_his.json"

CAT_NAMES = {
    "自然人", "中小投资者", "其他自然人", "机构投资者",
    "深股通投资者", "沪股通投资者", "机构", "沪股通", "深股通", "投资者分类",
}
RE_INST = re.compile(r"机构专用")
RE_NORTH = re.compile(r"(?:沪股通专用|深股通专用)")
RE_LASA = re.compile(r"(?:拉萨|山南|昌都)")
RE_QUANT = re.compile(
    r"(?:量化|华鑫.*上海分公司|国际金融.*上海分公司|中金.*上海分公司|中信.*上海分公司|"
    r"高盛|瑞银|开源.*西安西大街|国泰君安.*总部|国泰海通.*总部|摩根大通)"
)
RE_YOUZI = re.compile(
    r"(?:大连金马路|大连黄河路|六一中路|二纬路|东直门南大街|广渠门内大街|中信.*北京总部|"
    r"上海江苏路|长宁区江苏路|上海建国西路|杭州延安路|杭州广福|海阳西路|陕西分公司|"
    r"西安朱雀大街|南京太平南路|宁波桑田路|宁波和源路|上海宛平南路|上海红宝石路|"
    r"上海茅台路|北京长椿街|宜昌沿江大道|宜昌珍珠路|杭州上塘路|苏州留园路|"
    r"北京知春路|西安太华路|湖里大道|浙江互联网|佛山绿景路|佛山季华)"
)
YOUZI_DEPT_CODES = {
    "10657404", "10030463", "10318896", "10147201", "10045035", "10526806", "10361413",
    "10026729", "10000526027", "10025390", "10000147202", "10025054", "10046704",
    "10023415", "10000526029", "10102873", "10063083", "10456710", "10453418",
    "10024604", "10477800", "10119151", "10000213448",
}


def compute_detailed_lhb(keys: set[tuple[str, str]], cutoff: str) -> pd.DataFrame:
    """Parse raw LHB buy/sell strictly <= cutoff for target (date, code6) keys."""
    cols = ["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"]
    lb = pd.read_parquet(LHB_BUY_PQ, columns=cols)
    ls = pd.read_parquet(LHB_SELL_PQ, columns=cols)
    lb["side"] = "B"
    ls["side"] = "S"
    lhb = pd.concat([lb, ls], ignore_index=True)
    del lb, ls
    lhb["date_str"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb = lhb[lhb["date_str"] <= cutoff].copy()
    lhb["code6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)

    # Filter early to target keys
    key_df = pd.DataFrame(list(keys), columns=["date_str", "code6"])
    lhb = lhb.merge(key_df, on=["date_str", "code6"], how="inner")
    if lhb.empty:
        return pd.DataFrame(columns=["date_str", "code6"])

    lhb["dept_name"] = lhb["OPERATEDEPT_NAME"].astype(str).str.strip()
    lhb["dept_code"] = lhb["OPERATEDEPT_CODE"].astype(str).str.strip()
    lhb["exp_str"] = lhb["EXPLANATION"].astype(str)
    lhb = lhb[~lhb["dept_name"].isin(CAT_NAMES) & (~lhb["exp_str"].str.contains("严重异常期间", na=False))].copy()
    lhb["BUY"] = pd.to_numeric(lhb["BUY"], errors="coerce").fillna(0.0)
    lhb["SELL"] = pd.to_numeric(lhb["SELL"], errors="coerce").fillna(0.0)
    lhb["NET"] = pd.to_numeric(lhb["NET"], errors="coerce").fillna(0.0)

    # Buy-side count before side-dedup (so we know how many inst seats appeared in Buy-5)
    lhb["is_inst"] = lhb["dept_name"].str.contains(RE_INST, na=False)
    lhb["is_3d"] = lhb["exp_str"].str.contains("连续|三个交易日|3个交易日", na=False)

    buy_inst_cnt = (
        lhb[(lhb["side"] == "B") & lhb["is_inst"]]
        .groupby(["date_str", "code6", "TRADE_ID"], as_index=False)
        .size()
        .rename(columns={"size": "n_inst_buy5"})
    )

    # Dedup same seat appearing in both Buy5 and Sell5 within same TRADE_ID
    lhb = lhb.drop_duplicates(subset=["date_str", "code6", "TRADE_ID", "dept_name", "BUY", "SELL"]).copy()

    dnm = lhb["dept_name"]
    is_inst = lhb["is_inst"]
    is_north = (~is_inst) & (dnm.str.contains(RE_NORTH, na=False) | lhb["dept_code"].isin(["10434470", "10634757"]))
    is_lasa = (~is_inst) & (~is_north) & dnm.str.contains(RE_LASA, na=False) & (~dnm.str.contains("东亚", na=False))
    is_quant = (~is_inst) & (~is_north) & (~is_lasa) & dnm.str.contains(RE_QUANT, na=False)
    is_youzi = (~is_inst) & (~is_north) & (~is_lasa) & (~is_quant) & (
        lhb["dept_code"].isin(YOUZI_DEPT_CODES) | dnm.str.contains(RE_YOUZI, na=False)
    )

    net_v = lhb["NET"].to_numpy(dtype=np.float64)
    buy_v = lhb["BUY"].to_numpy(dtype=np.float64)
    sell_v = lhb["SELL"].to_numpy(dtype=np.float64)

    lhb["inst_net_yi"] = np.where(is_inst, net_v, 0.0) / 1e8
    lhb["inst_buy_yi"] = np.where(is_inst, buy_v, 0.0) / 1e8
    lhb["inst_sell_yi"] = np.where(is_inst, sell_v, 0.0) / 1e8
    lhb["inst_pos_cnt"] = (is_inst & (net_v > 0)).astype(np.int32)
    lhb["inst_neg_cnt"] = (is_inst & (net_v < 0)).astype(np.int32)
    lhb["inst_neg_amt_yi"] = np.where(is_inst & (net_v < 0), -net_v, 0.0) / 1e8
    lhb["youzi_net_yi"] = np.where(is_youzi, net_v, 0.0) / 1e8
    lhb["quant_net_yi"] = np.where(is_quant, net_v, 0.0) / 1e8
    lhb["north_net_yi"] = np.where(is_north, net_v, 0.0) / 1e8
    lhb["lasa_buy"] = np.where(is_lasa, buy_v, 0.0)
    lhb["tot_buy"] = buy_v / 1e8
    lhb["tot_sell"] = sell_v / 1e8

    per_tid = lhb.groupby(["date_str", "code6", "TRADE_ID", "is_3d"], as_index=False).agg(
        inst_net=("inst_net_yi", "sum"),
        inst_buy=("inst_buy_yi", "sum"),
        inst_sell=("inst_sell_yi", "sum"),
        n_inst_pos=("inst_pos_cnt", "sum"),
        n_inst_neg=("inst_neg_cnt", "sum"),
        inst_neg_amt=("inst_neg_amt_yi", "sum"),
        youzi_net=("youzi_net_yi", "sum"),
        quant_net=("quant_net_yi", "sum"),
        north_net=("north_net_yi", "sum"),
        lasa_buy=("lasa_buy", "sum"),
        tot_buy=("tot_buy", "sum"),
        tot_sell=("tot_sell", "sum"),
    )
    per_tid = per_tid.merge(buy_inst_cnt, on=["date_str", "code6", "TRADE_ID"], how="left")
    per_tid["n_inst_buy5"] = per_tid["n_inst_buy5"].fillna(0).astype(int)
    per_tid["lasa_buy_pct"] = np.where(
        per_tid["tot_buy"] > 0.0,
        np.clip(per_tid["lasa_buy"] / (per_tid["tot_buy"] * 1e8) * 100.0, 0.0, 100.0),
        0.0,
    )

    # Split 1-day vs 3-day per (date_str, code6)
    sub_1d = per_tid[~per_tid["is_3d"]].sort_values(["date_str", "code6", "inst_net", "TRADE_ID"], ascending=[True, True, False, True])
    best_1d = sub_1d.groupby(["date_str", "code6"], as_index=False).first()
    sub_3d = per_tid[per_tid["is_3d"]].sort_values(["date_str", "code6", "inst_net", "TRADE_ID"], ascending=[True, True, False, True])
    best_3d = sub_3d.groupby(["date_str", "code6"], as_index=False).first()
    best_all = per_tid.sort_values(["date_str", "code6", "inst_net", "is_3d", "TRADE_ID"], ascending=[True, True, False, True, True]).groupby(["date_str", "code6"], as_index=False).first()

    cnt_tid = per_tid.groupby(["date_str", "code6"]).agg(
        lhb_has_1d=("is_3d", lambda s: bool((~s).any())),
        lhb_has_3d=("is_3d", lambda s: bool(s.any())),
        n_1d_tids=("is_3d", lambda s: int((~s).sum())),
        n_3d_tids=("is_3d", lambda s: int(s.sum())),
    ).reset_index()

    out = cnt_tid.merge(
        best_all[["date_str", "code6", "is_3d", "inst_net", "inst_buy", "inst_sell", "n_inst_pos", "n_inst_neg", "n_inst_buy5", "inst_neg_amt", "youzi_net", "quant_net", "north_net", "lasa_buy_pct", "tot_buy", "tot_sell"]].rename(columns={
            "is_3d": "lhb_best_is_3d",
            "inst_net": "lhb_max_inst_net_yi",
            "inst_buy": "lhb_max_inst_buy_yi",
            "inst_sell": "lhb_max_inst_sell_yi",
            "n_inst_pos": "lhb_max_n_inst_pos",
            "n_inst_neg": "lhb_max_n_inst_neg",
            "n_inst_buy5": "lhb_max_n_inst_buy5",
            "inst_neg_amt": "lhb_max_inst_neg_amt_yi",
            "youzi_net": "lhb_max_youzi_net_yi",
            "quant_net": "lhb_max_quant_net_yi",
            "north_net": "lhb_max_north_net_yi",
            "lasa_buy_pct": "lhb_max_lasa_buy_pct",
            "tot_buy": "lhb_max_tot_buy_yi",
            "tot_sell": "lhb_max_tot_sell_yi",
        }),
        on=["date_str", "code6"],
        how="left",
    ).merge(
        best_1d[["date_str", "code6", "inst_net", "inst_buy", "inst_sell", "n_inst_pos", "n_inst_neg", "n_inst_buy5", "inst_neg_amt", "youzi_net", "quant_net", "north_net", "lasa_buy_pct", "tot_buy", "tot_sell"]].rename(columns={
            "inst_net": "lhb_1d_inst_net_yi",
            "inst_buy": "lhb_1d_inst_buy_yi",
            "inst_sell": "lhb_1d_inst_sell_yi",
            "n_inst_pos": "lhb_1d_n_inst_pos",
            "n_inst_neg": "lhb_1d_n_inst_neg",
            "n_inst_buy5": "lhb_1d_n_inst_buy5",
            "inst_neg_amt": "lhb_1d_inst_neg_amt_yi",
            "youzi_net": "lhb_1d_youzi_net_yi",
            "quant_net": "lhb_1d_quant_net_yi",
            "north_net": "lhb_1d_north_net_yi",
            "lasa_buy_pct": "lhb_1d_lasa_buy_pct",
            "tot_buy": "lhb_1d_tot_buy_yi",
            "tot_sell": "lhb_1d_tot_sell_yi",
        }),
        on=["date_str", "code6"],
        how="left",
    ).merge(
        best_3d[["date_str", "code6", "inst_net"]].rename(columns={"inst_net": "lhb_3d_inst_net_yi"}),
        on=["date_str", "code6"],
        how="left",
    )
    out["lhb_is_3d_only"] = out["lhb_has_3d"] & (~out["lhb_has_1d"])
    return out


def build_table2_atomic_lookup(cutoff: str) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load strictly PIT Table 2 (atomic 65+ features, zero fwd_* cols!) + stock-to-theme NPZ."""
    tag = cutoff.replace("-", "")
    npz = np.load(RES_DIR / f"_cache/stock_theme_pit_{tag}.npz", allow_pickle=True)
    cal = list(npz["cal"])
    d2i = {d: i for i, d in enumerate(cal)}
    codes = list(npz["codes"])
    c2j = {c: j for j, c in enumerate(codes)}
    sw2_list = list(npz["sw2_list"])
    sub_ids = list(npz["sub_ids"])
    stock_sw2 = npz["stock_sw2"]
    sub_mask = npz["sub_mask"]

    if cutoff == "2024-12-31":
        p_tr = pd.read_parquet(RES_DIR / "_cache/panel_pit_trunc2024.parquet")
        df_sc = s2.score_panel_all_tracks(p_tr)
    else:
        df_sc = pd.read_parquet(TABLE2_PQ)
        df_sc = df_sc[df_sc["trade_date"] <= cutoff].copy()

    keep_cols = [c for c in df_sc.columns if not c.startswith("fwd_")]
    df_sc = df_sc[keep_cols].copy()

    sw2_lu: dict[tuple[str, str], dict[str, Any]] = {}
    sub_lu: dict[tuple[str, str], dict[str, Any]] = {}
    mkt_t2: dict[str, dict[str, Any]] = {}

    for r in df_sc.to_dict("records"):
        key = (str(r["trade_date"]), str(r["theme_id"]))
        if r["theme_layer"] == "SW2":
            sw2_lu[key] = r
        else:
            sub_lu[key] = r

    sub_df = df_sc[(df_sc["theme_layer"] == "SUB_THEME") & (df_sc["n_const"] >= 5)].copy()
    for dt_s, g in sub_df.groupby("trade_date", sort=True):
        q1 = g[g["quadrant"] == "Q1_Resonance"]
        q2 = g[g["quadrant"] == "Q2_StealthFlow"]
        q3 = g[g["quadrant"] == "Q3_EmptyNoise"]
        q4 = g[g["quadrant"] == "Q4_BleedSource"]
        mkt_t2[str(dt_s)] = {
            "t2_q1_cnt": int(len(q1)),
            "t2_q2_cnt": int(len(q2)),
            "t2_q3_cnt": int(len(q3)),
            "t2_q4_cnt": int(len(q4)),
            "t2_q1_amt_share": float(q1["amt_share"].sum()),
            "t2_q1q2_amt_share": float(q1["amt_share"].sum() + q2["amt_share"].sum()),
            "t2_brk_cnt": int((g["F_spiral_break_alert"] == 1).sum()),
            "t2_max_sub_t4": float(g["score_track4_reflex"].max()),
            "t2_top3_sub_t4_mean": float(g["score_track4_reflex"].nlargest(3).mean()),
            "t2_top3_sub_spiral_mean": float(g["F_news_to_flow_spiral"].nlargest(3).mean()),
            "t2_bcn08_sub_cnt": int((g["F_beacon_20cm_08_cnt_2d"] >= 1).sum()),
        }

    meta = {
        "cal": cal, "d2i": d2i, "codes": codes, "c2j": c2j,
        "sw2_list": sw2_list, "sub_ids": sub_ids,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "feature_cols": [c for c in keep_cols if c not in ("trade_date", "theme_layer", "theme_id", "theme_name")],
    }
    return sw2_lu, sub_lu, mkt_t2, meta


def _build_five_board_trades(t1_all: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Build exact 2021-2026 独立五板 trades for BOTH All-10cm and SZ-only-avoid-letter."""
    raw_idx = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
    idx_maps: dict[str, dict[str, float]] = {}
    for k in ("sh000002", "sz399107", "sh000300"):
        idx_maps[k] = {str(dt)[:10]: float(px) for dt, px in raw_idx[k].items() if str(dt)[:10] <= cutoff}

    resets_map: dict[str, list[str]] = {}
    if SEVERE_HIS.exists():
        rows_s = json.loads(SEVERE_HIS.read_text(encoding="utf-8")).get("rows", [])
        res_tmp: dict[str, set[str]] = {}
        for r in rows_s:
            if len(r) >= 19:
                tag = str(r[2])
                if any(kw in tag for kw in ("10日100", "30日200", "同向异动", "停牌核查")):
                    dt = str(r[18])[:10]
                    if dt <= cutoff:
                        res_tmp.setdefault(str(r[0]).zfill(6), set()).add(dt)
        resets_map = {k: sorted(v) for k, v in res_tmp.items()}

    sub10 = t1_all[t1_all["mkt"].isin(["SH10", "SZ10"])].copy()
    cal_all = sorted(t1_all["date"].unique())
    d2i_all = {d: i for i, d in enumerate(cal_all)}

    def _calc_95(dates, closes, qfs, end_idx, idx_m, r_dates, frozen_idx):
        if frozen_idx < 0 or not idx_m:
            return None
        frz_d = str(dates[frozen_idx])
        cur_d = str(dates[end_idx])
        idx_prev = idx_m.get(frz_d)
        if not idx_prev:
            return None
        floor_d = max([rd for rd in r_dates if rd < cur_d], default="1900-01-01")
        cur_qf = float(qfs[end_idx] or 1.0)
        cands = []
        for jj in range(max(0, frozen_idx - 9), frozen_idx + 1):
            od = str(dates[jj])
            if od < floor_d:
                continue
            ib = idx_m.get(od)
            if not ib:
                continue
            oqf = float(qfs[jj] or 1.0)
            cands.append(float(closes[jj]) * oqf / cur_qf * (0.95 + idx_prev / ib))
        if not cands:
            return None
        return math.ceil(min(cands) * 100.0 - 1e-8) / 100.0

    trades = []
    for c6, g in sub10.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates = g["date"].to_numpy()
        names = g["name"].to_numpy()
        mkts = g["mkt"].to_numpy()
        opens = g["open"].to_numpy(dtype=np.float64)
        highs = g["high"].to_numpy(dtype=np.float64)
        closes = g["close"].to_numpy(dtype=np.float64)
        adj_c = g["adj_close"].to_numpy(dtype=np.float64)
        qfs = g["qfq_factor"].to_numpy(dtype=np.float64)
        open_rets = g["open_ret"].to_numpy(dtype=np.float64)
        amts = g["amt_yi"].to_numpy(dtype=np.float64)
        is_st_arr = g["is_st"].to_numpy(dtype=bool)
        is_zt = g["is_zt"].to_numpy(dtype=bool)
        is_yizi = g["is_yizi"].to_numpy(dtype=bool)
        is_dt = g["is_dt"].to_numpy(dtype=bool)
        streaks = g["streak"].to_numpy(dtype=np.int32)
        risk10 = g["reg_risk_10d"].to_numpy(dtype=np.int32)
        let10 = g["reg_letter_10d"].to_numpy(dtype=np.int32)
        halt10 = g["halt_10d"].to_numpy(dtype=np.int32)
        zdjk = g["zdjk_active"].to_numpy(dtype=bool)

        ex_short = "SH" if mkts[0] == "SH10" else "SZ"
        idx_m = idx_maps.get("sh000002" if ex_short == "SH" else "sz399107", {})
        r_dates = resets_map.get(c6, [])

        i = 0
        while i < n:
            if streaks[i] == 5 and (not is_st_arr[i]):
                j = i + 1
                entry_idx = None
                sig_idx = None
                while j < n:
                    if is_st_arr[j]:
                        break
                    # Must be next calendar trading day (not suspended)
                    if d2i_all[str(dates[j])] - d2i_all[str(dates[j - 1])] != 1:
                        break
                    if (not is_yizi[j]) and np.isfinite(open_rets[j]) and (open_rets[j] <= 0.055 + 1e-8) and opens[j] > 0:
                        entry_idx = j
                        sig_idx = j - 1
                        break
                    if is_zt[j]:
                        j += 1
                    else:
                        break
                end_walk = entry_idx if entry_idx is not None else j
                while end_walk < n and streaks[end_walk] >= 5:
                    end_walk += 1

                if entry_idx is not None and sig_idx is not None:
                    e_adj_open = opens[entry_idx] / (qfs[entry_idx] or 1.0)
                    hit = None
                    for k in range(entry_idx + 1, min(n, entry_idx + 4)):
                        p95 = _calc_95(dates, closes, qfs, k, idx_m, r_dates, k - 1)
                        if p95 is not None and highs[k] >= p95 + 0.01 - 1e-6:
                            fill_raw = max(opens[k], p95 + 0.01)
                            fill_adj = fill_raw / (qfs[k] or 1.0)
                            hit = (fill_adj, str(dates[k]), f"Day{k - entry_idx + 1}_DEV95", k)
                            break
                    if hit is None and entry_idx + 3 < n:
                        r4_i = entry_idx + 3
                        if not is_dt[r4_i]:
                            hit = (adj_c[r4_i], str(dates[r4_i]), "Day4_Close", r4_i)
                        else:
                            for k_def in range(r4_i + 1, n):
                                dt_px = np.floor(adj_c[k_def - 1] * (qfs[k_def] or 1.0) * 0.90 * 100.0 + 0.5) / 100.0
                                is_yz_dt = is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (highs[k_def] <= dt_px + 0.011)
                                if (not is_yz_dt) and opens[k_def] > 0:
                                    hit = (opens[k_def] / (qfs[k_def] or 1.0), str(dates[k_def]), "dt_defer_open", k_def)
                                    break

                    if hit is not None:
                        px_out, ex_dt, ex_rs, ex_i = hit
                        # Daily MTM multipliers (0bps gross)
                        segs = []
                        p_prev = e_adj_open
                        for kk in range(entry_idx, ex_i + 1):
                            p_cur = adj_c[kk] if kk < ex_i else px_out
                            segs.append([str(dates[kk]), float(p_cur / p_prev)])
                            p_prev = p_cur
                        gross_ret = float(px_out / e_adj_open - 1.0)
                        reg_sig = int((risk10[sig_idx] >= 2) or (let10[sig_idx] >= 1) or (halt10[sig_idx] >= 1) or bool(zdjk[sig_idx]))
                        trades.append({
                            "c6": c6,
                            "name": str(names[sig_idx]),
                            "mkt": ex_short,
                            "sig_date": str(dates[sig_idx]),
                            "buy_date": str(dates[entry_idx]),
                            "exit_date": ex_dt,
                            "exit_reason": ex_rs,
                            "amt_yi": round(float(amts[sig_idx]), 3),
                            "open_ret": round(float(open_rets[entry_idx]), 5),
                            "reg_any_flag": reg_sig,
                            "gross_ret": round(gross_ret, 6),
                            "net_ret_030": round((1.0 + gross_ret) * (1.0 - 0.003) - 1.0, 6),
                            "net_ret_080": round((1.0 + gross_ret) * (1.0 - 0.008) - 1.0, 6),
                            "segs_json": json.dumps(segs),
                        })
                i = max(i + 1, end_walk)
            else:
                i += 1
    return pd.DataFrame(trades).sort_values(["buy_date", "amt_yi", "c6"], ascending=[True, False, True]).reset_index(drop=True)


def run_build(cutoff: str, tag_name: str) -> dict[str, Any]:
    t0 = time.time()
    print(f"[Step 0] Building strictly PIT dataset cutoff={cutoff} ({tag_name})...", flush=True)

    # 1. Load Table 1 strictly <= cutoff
    cols_t1 = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi",
        "lock_top10_pct", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi",
        "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
        "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
    ]
    t1 = pd.read_parquet(TABLE1_PQ, columns=cols_t1, filters=[("date", "<=", cutoff)])
    t1 = t1.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    cal = sorted(t1["date"].unique().tolist())
    d2i = {d: i for i, d in enumerate(cal)}

    # Compute daily market aggregates strictly <= T0
    mkt_agg = t1.groupby("date", sort=True).agg(
        mkt_total_amt_yi=("amt_yi", "sum"),
        mkt_zt_cnt=("is_zt", "sum"),
        mkt_dt_cnt=("is_dt", "sum"),
        mkt_stock_cnt=("code6", "count"),
        mkt_ew_ret=("ret", "mean"),
    ).reset_index()

    t1_20 = t1[t1["code6"].str[:2].isin(["30", "68"]) & (~t1["is_st"])].copy()
    t1_20 = t1_20.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    g20 = t1_20.groupby("code6", sort=False)
    t1_20["prev_date"] = g20["date"].shift(1)
    t1_20["prev_is_zt"] = g20["is_zt"].shift(1)
    t1_20["prev_inst_05"] = g20["lhb_inst_net_yi"].shift(1) >= 0.5
    t1_20["prev_gap1"] = (t1_20["date"].map(d2i) - t1_20["prev_date"].map(d2i)) == 1

    # Today's T0 realized open & close return of yesterday's 20cm ZT stocks (strictly known at T0!)
    zt_prev = t1_20[(t1_20["prev_is_zt"] == True) & (t1_20["prev_gap1"])]
    zt_prev_agg = zt_prev.groupby("date", sort=True).agg(
        mkt_20cm_prev_zt_1d_open_mean=("open_ret", "mean"),
        mkt_20cm_prev_zt_1d_ret_mean=("ret", "mean"),
        mkt_20cm_prev_zt_1d_cnt=("code6", "count"),
    ).reset_index()
    inst_prev = zt_prev[zt_prev["prev_inst_05"] == True]
    inst_prev_agg = inst_prev.groupby("date", sort=True).agg(
        mkt_20cm_prev_inst05_1d_ret_mean=("ret", "mean"),
        mkt_20cm_prev_inst05_1d_cnt=("code6", "count"),
    ).reset_index()

    agg20 = t1_20.groupby("date", sort=True).agg(
        mkt_20cm_zt_cnt=("is_zt", "sum"),
        mkt_20cm_dt_cnt=("is_dt", "sum"),
        mkt_20cm_ew_ret=("ret", "mean"),
        mkt_20cm_inst05_cnt=("lhb_inst_net_yi", lambda s: int((s.fillna(0) >= 0.5).sum())),
        mkt_20cm_inst08_cnt=("lhb_inst_net_yi", lambda s: int((s.fillna(0) >= 0.8).sum())),
    ).reset_index()

    # Build Table 2 atomic lookup
    sw2_lu, sub_lu, mkt_t2, t2_meta = build_table2_atomic_lookup(cutoff)

    if tag_name == "full":
        mkt_df = mkt_agg.merge(agg20, on="date", how="left").merge(zt_prev_agg, on="date", how="left").merge(inst_prev_agg, on="date", how="left")
        t2_mkt_df = pd.DataFrame([{"date": k, **v} for k, v in mkt_t2.items()])
        mkt_df = mkt_df.merge(t2_mkt_df, on="date", how="left").sort_values("date").reset_index(drop=True)
        # Index MA20/MA60 strictly causal
        raw_idx = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
        for idx_code, pfx in [("sh000300", "hs300"), ("sz399107", "sz399107"), ("sh000002", "sh000002")]:
            s_px = pd.Series({str(dt)[:10]: float(px) for dt, px in raw_idx[idx_code].items() if str(dt)[:10] <= cutoff}).sort_index()
            ma20 = s_px.rolling(20, min_periods=10).mean()
            ma60 = s_px.rolling(60, min_periods=20).mean()
            ret1 = s_px.pct_change()
            ret20 = s_px.pct_change(20)
            idf = pd.DataFrame({
                "date": s_px.index,
                f"{pfx}_ret1": ret1.values,
                f"{pfx}_ret20": ret20.values,
                f"{pfx}_dist_ma20": (s_px / ma20 - 1.0).values,
                f"{pfx}_dist_ma60": (s_px / ma60 - 1.0).values,
            })
            mkt_df = mkt_df.merge(idf, on="date", how="left")
        # 20cm EW index causal trend
        ew20_nav = (1.0 + mkt_df["mkt_20cm_ew_ret"].fillna(0.0)).cumprod()
        mkt_df["ew20cm_dist_ma20"] = ew20_nav / ew20_nav.rolling(20, min_periods=10).mean() - 1.0
        mkt_df["ew20cm_dist_ma60"] = ew20_nav / ew20_nav.rolling(60, min_periods=20).mean() - 1.0
        mkt_df["mkt_20cm_zt_1d_ret_ma5"] = mkt_df["mkt_20cm_prev_zt_1d_ret_mean"].rolling(5, min_periods=1).mean()
        mkt_df["mkt_20cm_zt_1d_open_ma5"] = mkt_df["mkt_20cm_prev_zt_1d_open_mean"].rolling(5, min_periods=1).mean()
        mkt_df.to_parquet(CACHE_DIR / "market_daily_pit.parquet", index=False)

        # Build 5-board trades
        fb_df = _build_five_board_trades(t1, cutoff)
        fb_df.to_parquet(CACHE_DIR / "five_board_trades_full.parquet", index=False)
        print(f"  [Five-Board Built] n={len(fb_df)} (SZ={int((fb_df['mkt']=='SZ').sum())}, SH={int((fb_df['mkt']=='SH').sum())})")

    # Merge market daily amt onto 20cm slice for normalization
    mkt_amt_map = dict(zip(mkt_agg["date"], mkt_agg["mkt_total_amt_yi"]))
    mkt_zt20_map = dict(zip(agg20["date"], agg20["mkt_20cm_zt_cnt"]))
    mkt_i05_map = dict(zip(agg20["date"], agg20["mkt_20cm_inst05_cnt"]))
    mkt_i08_map = dict(zip(agg20["date"], agg20["mkt_20cm_inst08_cnt"]))

    # 2. Identify exact base universe inside 20cm
    c2 = t1_20["code6"].str[:2]
    t1_20["t_idx"] = t1_20["date"].map(d2i)
    # Build per-code6 index slices for forward path extraction
    by_code: dict[str, pd.DataFrame] = {c: g.reset_index(drop=True) for c, g in t1_20.groupby("code6", sort=False)}

    base_rows = []
    fwd_paths: dict[tuple[str, str], dict[str, Any]] = {}

    for c6, g in by_code.items():
        dates = g["date"].to_numpy()
        t_idxs = g["t_idx"].to_numpy(dtype=np.int32)
        is_st_a = g["is_st"].to_numpy(dtype=bool)
        ldays = g["listed_days"].to_numpy(dtype=np.int32)
        is_zt_a = g["is_zt"].to_numpy(dtype=bool)
        is_yizi_a = g["is_yizi"].to_numpy(dtype=bool)
        is_dt_a = g["is_dt"].to_numpy(dtype=bool)
        inst_a = g["lhb_inst_net_yi"].fillna(0.0).to_numpy(dtype=np.float64)
        zdjk_a = g["zdjk_active"].to_numpy(dtype=bool)
        halt_a = g["halt_10d"].to_numpy(dtype=np.int32)
        risk_a = g["reg_risk_10d"].to_numpy(dtype=np.int32)
        opens = g["open"].to_numpy(dtype=np.float64)
        highs = g["high"].to_numpy(dtype=np.float64)
        lows = g["low"].to_numpy(dtype=np.float64)
        closes = g["close"].to_numpy(dtype=np.float64)
        pre_c = g["pre_close"].to_numpy(dtype=np.float64)
        adj_c = g["adj_close"].to_numpy(dtype=np.float64)
        qfs = g["qfq_factor"].to_numpy(dtype=np.float64)
        rets = g["ret"].to_numpy(dtype=np.float64)
        open_rets = g["open_ret"].to_numpy(dtype=np.float64)
        amts = g["amt_yi"].to_numpy(dtype=np.float64)
        turns = g["turn_pct"].to_numpy(dtype=np.float64)

        n = len(g)
        last_sig_ti = -9999
        for i in range(n - 1):
            if is_st_a[i] or ldays[i] < 10 or (not is_zt_a[i]) or inst_a[i] < 0.5:
                continue
            if zdjk_a[i] or halt_a[i] != 0 or risk_a[i] != 0:
                continue
            ei = i + 1
            # Strictly next market trading day (no T+1 suspension skip!)
            if (t_idxs[ei] - t_idxs[i]) != 1:
                continue
            if opens[ei] <= 0 or is_yizi_a[ei]:
                continue

            sdt = str(dates[i])
            bdt = str(dates[ei])
            row_dict = g.iloc[i].to_dict()
            row_dict["sig_date"] = sdt
            row_dict["buy_date"] = bdt
            row_dict["board_20cm"] = "CYB" if c6[:2] == "30" else "KCB"
            row_dict["t0_t_idx"] = int(t_idxs[i])
            row_dict["t1_open"] = float(opens[ei])
            row_dict["t1_adj_open"] = float(opens[ei] / (qfs[ei] or 1.0))
            row_dict["t1_open_ret"] = float(open_rets[ei])
            row_dict["t1_ret"] = float(rets[ei])
            row_dict["t1_is_zt"] = bool(is_zt_a[ei])
            row_dict["t1_is_dt"] = bool(is_dt_a[ei])
            row_dict["t1_close_lt_open"] = bool(closes[ei] < opens[ei])
            row_dict["t1_intraday_ret"] = float(closes[ei] / opens[ei] - 1.0)
            row_dict["days_since_prev_sig"] = int(t_idxs[i] - last_sig_ti) if last_sig_ti > -9000 else 999
            last_sig_ti = int(t_idxs[i])

            # Candle features on T0
            pc0 = float(pre_c[i]) if pre_c[i] > 0 else float(closes[i] / (1.0 + rets[i]))
            row_dict["t0_upper_shadow"] = float((highs[i] - closes[i]) / pc0) if pc0 > 0 else 0.0
            row_dict["t0_lower_shadow"] = float((min(opens[i], closes[i]) - lows[i]) / pc0) if pc0 > 0 else 0.0
            row_dict["amt_surge_20d"] = float(amts[i] / max(float(row_dict.get("amt_20d_mean") or amts[i]), 1e-6))
            row_dict["turn_surge_20d"] = float(turns[i] / max(float(row_dict.get("turn_20d_mean") or turns[i]), 1e-6))
            row_dict["mkt_total_amt_yi"] = float(mkt_amt_map.get(sdt, 10000.0))
            row_dict["mkt_20cm_zt_cnt"] = int(mkt_zt20_map.get(sdt, 0))
            row_dict["same_day_20cm_inst05_cnt"] = int(mkt_i05_map.get(sdt, 0))
            row_dict["same_day_20cm_inst08_cnt"] = int(mkt_i08_map.get(sdt, 0))

            # Store forward path slice from i (T0) through min(n, i + 25)
            hi = min(n, i + 25)
            sl_d = slice(i, hi)
            # Compute effective limit-down price for each bar in path to detect yizi_dt accurately
            dt_yizi_arr = np.zeros(hi - i, dtype=bool)
            for kk in range(1, hi - i):
                idx_k = i + kk
                if is_dt_a[idx_k]:
                    dt_px = math.floor(adj_c[idx_k - 1] * (qfs[idx_k] or 1.0) * 0.80 * 100.0 + 0.5) / 100.0
                    dt_yizi_arr[kk] = (opens[idx_k] <= dt_px + 0.011) and (highs[idx_k] <= dt_px + 0.011)

            fwd_paths[(sdt, c6)] = {
                "dates": [str(x) for x in dates[sl_d]],
                "t_idxs": t_idxs[sl_d].tolist(),
                "opens": opens[sl_d].copy(),
                "highs": highs[sl_d].copy(),
                "lows": lows[sl_d].copy(),
                "closes": closes[sl_d].copy(),
                "adj_opens": (opens[sl_d] / np.where(qfs[sl_d] > 0, qfs[sl_d], 1.0)).copy(),
                "adj_highs": (highs[sl_d] / np.where(qfs[sl_d] > 0, qfs[sl_d], 1.0)).copy(),
                "adj_lows": (lows[sl_d] / np.where(qfs[sl_d] > 0, qfs[sl_d], 1.0)).copy(),
                "adj_closes": adj_c[sl_d].copy(),
                "rets": rets[sl_d].copy(),
                "open_rets": open_rets[sl_d].copy(),
                "is_zt": is_zt_a[sl_d].copy(),
                "is_dt": is_dt_a[sl_d].copy(),
                "is_yizi": is_yizi_a[sl_d].copy(),
                "is_yizi_dt": dt_yizi_arr,
                "amts": amts[sl_d].copy(),
            }

            # Standard D1..D5 baseline return preview (with dt deferral)
            e_adj_op = float(opens[ei] / (qfs[ei] or 1.0))
            for h_days in (2, 3, 4, 5):
                tgt = ei + h_days - 1
                if tgt < n:
                    ex_k = None
                    if not is_dt_a[tgt]:
                        ex_k = (adj_c[tgt], str(dates[tgt]), f"D{h_days}_Close")
                    else:
                        for kd in range(tgt + 1, n):
                            dt_px = math.floor(adj_c[kd - 1] * (qfs[kd] or 1.0) * 0.80 * 100.0 + 0.5) / 100.0
                            yz_dt = is_dt_a[kd] and (opens[kd] <= dt_px + 0.011) and (highs[kd] <= dt_px + 0.011)
                            if (not yz_dt) and opens[kd] > 0:
                                ex_k = (opens[kd] / (qfs[kd] or 1.0), str(dates[kd]), "dt_defer_open")
                                break
                    if ex_k is not None:
                        gr = float(ex_k[0] / e_adj_op - 1.0)
                        row_dict[f"d{h_days}_exit_date"] = ex_k[1]
                        row_dict[f"d{h_days}_exit_reason"] = ex_k[2]
                        row_dict[f"d{h_days}_gross_ret"] = gr
                        row_dict[f"d{h_days}_net_030"] = (1.0 + gr) * (1.0 - 0.003) - 1.0
                        row_dict[f"d{h_days}_net_080"] = (1.0 + gr) * (1.0 - 0.008) - 1.0
                    else:
                        row_dict[f"d{h_days}_exit_date"] = None
                        row_dict[f"d{h_days}_exit_reason"] = "Pending"
                        row_dict[f"d{h_days}_gross_ret"] = np.nan
                        row_dict[f"d{h_days}_net_030"] = np.nan
                        row_dict[f"d{h_days}_net_080"] = np.nan
                else:
                    row_dict[f"d{h_days}_exit_date"] = None
                    row_dict[f"d{h_days}_exit_reason"] = "Pending"
                    row_dict[f"d{h_days}_gross_ret"] = np.nan
                    row_dict[f"d{h_days}_net_030"] = np.nan
                    row_dict[f"d{h_days}_net_080"] = np.nan
            base_rows.append(row_dict)

    base_df = pd.DataFrame(base_rows).sort_values(["sig_date", "code6"], kind="mergesort").reset_index(drop=True)
    print(f"  [Base Pool] rows={len(base_df)} ({base_df['sig_date'].min()} .. {base_df['sig_date'].max()})", flush=True)

    # 3. Attach detailed raw LHB parsing
    keys = set(zip(base_df["sig_date"], base_df["code6"]))
    lhb_det = compute_detailed_lhb(keys, cutoff)
    base_df = base_df.merge(lhb_det, left_on=["sig_date", "code6"], right_on=["date_str", "code6"], how="left")
    if "date_str" in base_df.columns:
        base_df.drop(columns=["date_str"], inplace=True)

    # Normalized institutional conviction metrics (strictly <= T0)
    rfm = base_df["real_free_mcap_yi"].to_numpy(dtype=np.float64)
    fmv = base_df["float_mv_yi"].to_numpy(dtype=np.float64)
    amt = base_df["amt_yi"].to_numpy(dtype=np.float64)
    mkt_a = base_df["mkt_total_amt_yi"].to_numpy(dtype=np.float64)

    for pfx, src_col in [("max", "lhb_inst_net_yi"), ("1d", "lhb_1d_inst_net_yi")]:
        v = pd.to_numeric(base_df[src_col], errors="coerce").to_numpy(dtype=np.float64)
        base_df[f"inst_{pfx}_over_amt"] = np.where(amt > 0, v / amt, np.nan)
        base_df[f"inst_{pfx}_over_rfm"] = np.where(rfm > 0, v / rfm, np.nan)
        base_df[f"inst_{pfx}_over_fmv"] = np.where(fmv > 0, v / fmv, np.nan)
        base_df[f"inst_{pfx}_mkt1t_norm"] = np.where(mkt_a > 0, v / (mkt_a / 10000.0), np.nan)

    for pfx in ("max", "1d"):
        ib = pd.to_numeric(base_df[f"lhb_{pfx}_inst_buy_yi"], errors="coerce").fillna(0.0)
        is_ = pd.to_numeric(base_df[f"lhb_{pfx}_inst_sell_yi"], errors="coerce").fillna(0.0)
        inet = pd.to_numeric(base_df[f"lhb_{pfx}_inst_net_yi"], errors="coerce")
        base_df[f"inst_{pfx}_gross_sum_yi"] = ib + is_
        base_df[f"inst_{pfx}_net_ratio"] = np.where((ib + is_) > 0, inet / (ib + is_), np.nan)
        base_df[f"inst_{pfx}_no_sell_seat"] = (pd.to_numeric(base_df[f"lhb_{pfx}_n_inst_neg"], errors="coerce").fillna(0) == 0)

    # 4. Attach ALL atomic Table 2 features (sub_* & sw2_* + dual_*)
    t2_d2i = t2_meta["d2i"]
    t2_c2j = t2_meta["c2j"]
    sw2_list = t2_meta["sw2_list"]
    sub_ids = t2_meta["sub_ids"]
    stock_sw2 = t2_meta["stock_sw2"]
    sub_mask = t2_meta["sub_mask"]
    fcols = t2_meta["feature_cols"]

    t2_rows = []
    for r in base_df.itertuples(index=False):
        sdt = str(r.sig_date)
        c6 = str(r.code6)
        ti = t2_d2i.get(sdt)
        j = t2_c2j.get(c6)
        d_out: dict[str, Any] = {}
        if ti is None or j is None:
            d_out["ml_ok"] = 0
            d_out["sw2_name"] = ""
            d_out["best_sub_id"] = ""
            d_out["best_sub_name"] = ""
            d_out["n_mapped_subs"] = 0
            d_out["any_brk"] = 0
            d_out["any_q1_res"] = 0
            d_out["any_q4_bleed"] = 0
            d_out["all_q3_noise"] = 0
            d_out["dual_t4"] = 50.0
            d_out["dual_t4_nobrk"] = 50.0
            d_out["dual_t2"] = 50.0
            t2_rows.append(d_out)
            continue

        sw2_i = int(stock_sw2[ti, j])
        sw2_nm = sw2_list[sw2_i] if sw2_i >= 0 else ""
        sw_r = sw2_lu.get((sdt, sw2_nm), {})

        mval = int(sub_mask[ti, j])
        sub_recs = []
        for si, tid in enumerate(sub_ids):
            if (mval >> si) & 1:
                sr = sub_lu.get((sdt, tid))
                if sr:
                    sub_recs.append(sr)

        if sub_recs:
            best_sr = max(sub_recs, key=lambda x: (float(x["score_track4_reflex"]), float(x["score_track2_money"]), str(x["theme_id"])))
            best_nb = max(sub_recs, key=lambda x: (float(x["score_t4_no_brk_pen"]), float(x["score_track2_money"]), str(x["theme_id"])))
            dual_t4 = 0.65 * float(best_sr["score_track4_reflex"]) + 0.35 * float(sw_r.get("score_track4_reflex", 50.0))
            dual_t4_nb = 0.65 * float(best_nb["score_t4_no_brk_pen"]) + 0.35 * float(sw_r.get("score_t4_no_brk_pen", 50.0))
            dual_t2 = 0.65 * float(max(x["score_track2_money"] for x in sub_recs)) + 0.35 * float(sw_r.get("score_track2_money", 50.0))
            any_brk = int(any(int(x["F_spiral_break_alert"]) == 1 for x in sub_recs) or int(sw_r.get("F_spiral_break_alert", 0)) == 1)
            any_q1 = int(any(x["quadrant"] == "Q1_Resonance" for x in sub_recs))
            any_q4 = int(any(x["quadrant"] == "Q4_BleedSource" for x in sub_recs))
            all_q3 = int(all(x["quadrant"] == "Q3_EmptyNoise" for x in sub_recs))
            any_sub_unbroken_45 = int(any((int(x["F_spiral_break_alert"]) == 0) and (float(x["score_track4_reflex"]) >= 45.0) for x in sub_recs))
            d_out["best_sub_id"] = str(best_sr["theme_id"])
            d_out["best_sub_name"] = str(best_sr["theme_name"])
            d_out["nb_sub_brk"] = int(best_nb["F_spiral_break_alert"])
            d_out["nb_sub_t4"] = float(best_nb["score_t4_no_brk_pen"])
            d_out["n_mapped_subs"] = len(sub_recs)
        else:
            best_sr = sw_r
            dual_t4 = float(sw_r.get("score_track4_reflex", 50.0))
            dual_t4_nb = float(sw_r.get("score_t4_no_brk_pen", 50.0))
            dual_t2 = float(sw_r.get("score_track2_money", 50.0))
            any_brk = int(sw_r.get("F_spiral_break_alert", 0))
            any_q1 = int(sw_r.get("quadrant") == "Q1_Resonance")
            any_q4 = int(sw_r.get("quadrant") == "Q4_BleedSource")
            all_q3 = int(sw_r.get("quadrant") == "Q3_EmptyNoise")
            any_sub_unbroken_45 = int((any_brk == 0) and (dual_t4 >= 45.0))
            d_out["best_sub_id"] = sw2_nm
            d_out["best_sub_name"] = sw2_nm
            d_out["nb_sub_brk"] = int(sw_r.get("F_spiral_break_alert", 0))
            d_out["nb_sub_t4"] = float(sw_r.get("score_t4_no_brk_pen", 50.0))
            d_out["n_mapped_subs"] = 0

        d_out["ml_ok"] = 1
        d_out["sw2_name"] = sw2_nm
        d_out["any_brk"] = any_brk
        d_out["any_q1_res"] = any_q1
        d_out["any_q4_bleed"] = any_q4
        d_out["all_q3_noise"] = all_q3
        d_out["any_sub_unbroken_45"] = any_sub_unbroken_45
        d_out["dual_t4"] = round(dual_t4, 3)
        d_out["dual_t4_nobrk"] = round(dual_t4_nb, 3)
        d_out["dual_t2"] = round(dual_t2, 3)

        for fc in fcols:
            v_sub = best_sr.get(fc)
            v_sw2 = sw_r.get(fc)
            d_out[f"sub_{fc}"] = v_sub
            d_out[f"sw2_{fc}"] = v_sw2
        t2_rows.append(d_out)

    t2_df = pd.DataFrame(t2_rows)
    master = pd.concat([base_df.reset_index(drop=True), t2_df.reset_index(drop=True)], axis=1)

    # Save parquet + forward paths pickle
    master.to_parquet(CACHE_DIR / f"master_{tag_name}.parquet", index=False)
    with open(CACHE_DIR / f"fwd_paths_{tag_name}.pkl", "wb") as fp:
        pickle.dump(fwd_paths, fp, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"  [Saved] master_{tag_name}.parquet shape={master.shape} in {time.time() - t0:.2f}s", flush=True)
    return {"cutoff": cutoff, "rows": len(master), "cols": master.shape[1]}


def main() -> None:
    m_full = run_build("2026-12-02", "full")
    m_tr = run_build("2024-12-31", "trunc2024")

    # Verify zero truncation drift at master feature level up to safe horizon 2024-12-16
    df_f = pd.read_parquet(CACHE_DIR / "master_full.parquet")
    df_t = pd.read_parquet(CACHE_DIR / "master_trunc2024.parquet")
    safe = "2024-12-16"
    f_sub = df_f[df_f["sig_date"] <= safe].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    t_sub = df_t[df_t["sig_date"] <= safe].sort_values(["sig_date", "code6"]).reset_index(drop=True)
    assert len(f_sub) == len(t_sub), f"Row mismatch: {len(f_sub)} vs {len(t_sub)}"
    num_cols = [c for c in f_sub.columns if f_sub[c].dtype.kind in "fiub" and not re.match(r"^d[2345]_", c)]
    diffs = {}
    for c in num_cols:
        a = pd.to_numeric(f_sub[c], errors="coerce").astype(np.float64).fillna(-999999.0).to_numpy()
        b = pd.to_numeric(t_sub[c], errors="coerce").astype(np.float64).fillna(-999999.0).to_numpy()
        d = float(np.max(np.abs(a - b)))
        if d > 1e-6:
            diffs[c] = d
    print(f"[Step 0 TRUNC CHECK <= {safe}] rows={len(f_sub)} feature diffs > 1e-6: {diffs}")
    assert len(diffs) == 0, f"Truncation drift detected: {diffs}"


if __name__ == "__main__":
    main()
