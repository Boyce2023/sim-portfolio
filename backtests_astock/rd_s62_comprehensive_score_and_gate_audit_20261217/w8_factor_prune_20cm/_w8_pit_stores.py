#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_pit_stores.py — Preload strictly PIT 5-year stores (2020-2026) for 20cm reconstruction."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w8_common import ABN_SP_PQ, S5_CACHE, S6_CACHE, SCRIPTS, SFC_PQ, SIM, SW_PIT_PQ, THM_MASTER_PQ, W3A_PKL

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import fast_20cm_ranglu_today as f20  # noqa: E402
import s44_rules_engine as eng  # noqa: E402


def load_kpl_all() -> dict[str, list[tuple[str, list[Any]]]]:
    kpl_raw: dict[str, dict[str, list[Any]]] = defaultdict(dict)
    for fp, is_v2 in [(f20.KPL_MERGED, False), (f20.KPL_V2, True)]:
        if not fp.exists():
            continue
        with open(fp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt_s = str(obj.get("date", ""))[:10]
                if not ("2020-05-01" <= dt_s <= "2026-12-16"):
                    continue
                for p in obj.get("plates", []):
                    pn = str(p.get("plate") or "").strip()
                    if not pn:
                        continue
                    stks = list(p.get("stocks") or [])
                    if (is_v2 and (stks or pn not in kpl_raw[dt_s])) or (pn not in kpl_raw[dt_s]):
                        kpl_raw[dt_s][pn] = stks
    return {dt_s: list(pm.items()) for dt_s, pm in kpl_raw.items()}


def load_sw2_pit_full(dates: list[str]) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "sw2", "start_date", "end_date", "is_sw2021"])
    sw = sw[sw["is_sw2021"].eq(True) & sw["sw2"].notna()].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw = sw.sort_values(["c6", "sd"])
    thm = pd.read_parquet(THM_MASTER_PQ, columns=["code6", "sw2"])
    thm["c6"] = thm["code6"].astype(str).str.zfill(6)
    fallback = {str(r.c6): str(r.sw2).strip() for r in thm.itertuples(index=False) if pd.notna(r.sw2) and str(r.sw2).strip()}
    by_c6: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for r in sw.itertuples(index=False):
        by_c6[str(r.c6)].append((str(r.sd), str(r.ed), str(r.sw2).strip()))
    return dict(by_c6), fallback


def compute_ice_map(sf: pd.DataFrame) -> dict[str, int]:
    d = sf[["date", "code6", "is_st", "listed_days", "high", "pre_close", "ret", "is_zt", "is_dt", "streak"]].copy()
    lim = np.where(d["code6"].str.startswith(("300", "301", "688", "689")), 0.20,
          np.where(d["code6"].str.startswith(("920", "43", "83", "87")), 0.30, 0.10))
    pc = d["pre_close"].astype(float).clip(lower=1e-6)
    zt_px = np.round(pc * (1.0 + lim), 2)
    hit_zt = (~d["is_st"].eq(True)) & (d["listed_days"] > 5) & (d["high"].astype(float) >= zt_px - 0.011) & ((d["high"].astype(float) / pc - 1.0) >= (lim - 0.006))
    d["is_zb"] = hit_zt & (~d["is_zt"].eq(True))
    same_prev = d["code6"] == d["code6"].shift(1)
    d["prev_lb"] = np.where(same_prev, d["streak"].shift(1).fillna(0) >= 2, False)
    d["up_flag"] = d["ret"] > 0
    dm = d.groupby("date").agg(mkt_n=("code6", "count"), mkt_zt=("is_zt", "sum"), mkt_dt=("is_dt", "sum"), mkt_up=("up_flag", "sum")).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_prev_lb_prem"] = d[d["prev_lb"]].groupby("date")["ret"].mean()
    ice_f = (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0.0) < -0.015)
    st_arr, cur = [], 0
    for f in ice_f.fillna(False).astype(bool):
        cur = cur + 1 if f else 0
        st_arr.append(cur)
    m3 = pd.Series(st_arr, index=dm.index).rolling(3, min_periods=1).max().astype(int)
    return m3.to_dict()


def compute_seesaw_5y(sf: pd.DataFrame, all_dts: list[str], c3_ret_map: dict[str, float]) -> dict[str, dict[str, Any]]:
    ns = sf[~sf["is_st"].eq(True)]
    tot_amt = ns.groupby("date")["amt_yi"].sum()
    top50_amt = ns.sort_values(["date", "amt_yi"], ascending=[True, False]).groupby("date").head(50).groupby("date")["amt_yi"].sum()
    t50_sh = (top50_amt / tot_amt.replace(0.0, np.nan)).reindex(all_dts)
    q70 = t50_sh.rolling(120, min_periods=30).quantile(0.70)
    big_vol = {d: bool(pd.notna(t50_sh.loc[d]) and pd.notna(q70.loc[d]) and t50_sh.loc[d] >= q70.loc[d]) for d in all_dts}

    tm = pq.read_table(f20.THEME_MASTER_PQ, columns=["code6", "sw2"]).to_pandas()
    sw2_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw2"].astype(str)))

    d2i = {d: i for i, d in enumerate(all_dts)}
    sf_s = sf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    sf_s["di"] = sf_s["date"].map(d2i)
    g = sf_s.groupby("code6", sort=False)
    sf_s["di_diff3"] = sf_s["di"] - g["di"].shift(3)
    sf_s["amt4"] = g["amt_yi"].rolling(4).mean().reset_index(level=0, drop=True)
    sf_s["ret4"] = np.expm1(np.log1p(sf_s["ret"].clip(lower=-0.99)).groupby(sf_s["code6"], sort=False).rolling(4).sum().reset_index(level=0, drop=True))
    sf_s["min_r"] = g["ret"].rolling(4).min().reset_index(level=0, drop=True)
    sf_s["max_stk"] = g["streak"].rolling(4).max().reset_index(level=0, drop=True)
    sf_s["yang_co"] = (sf_s["close"] > sf_s["open"]).astype(np.int8).groupby(sf_s["code6"], sort=False).rolling(4).sum().reset_index(level=0, drop=True)

    v = sf_s[(sf_s["di_diff3"] == 3) & (sf_s["date"] >= "2020-12-01")].copy()
    v["ex4"] = v["ret4"] - v.groupby("date")["ret4"].transform("median")
    v["is_lead"] = (
        (~v["is_st"].eq(True)) & (v["float_mv_yi"] >= 60.0) & (v["amt4"] >= 4.0)
        & (v["ret4"] >= 0.06) & (v["ex4"] >= 0.06) & (v["min_r"] > -0.055)
        & (v["max_stk"] <= 2) & (v["yang_co"] >= 3)
    )
    v["sw2"] = v["code6"].map(sw2_map)
    sw_by_dt: dict[str, dict[str, int]] = defaultdict(dict)
    for (dt_s, sw), cnt in v.dropna(subset=["sw2"]).groupby(["date", "sw2"])["is_lead"].sum().astype(int).items():
        sw_by_dt[str(dt_s)][str(sw)] = int(cnt)
    return {
        dt_s: {"ok": True, "quad1": bool((c3_ret_map.get(dt_s, 0.0) > 0.0) and big_vol.get(dt_s, False)),
               "sw2_map": sw2_map, "sw2_leaders": sw_by_dt.get(dt_s, {})}
        for dt_s in all_dts if dt_s >= "2020-12-01"
    }


def load_all_stores(max_dt: str = "2026-12-14") -> dict[str, Any]:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "open_ret", "ret", "ret_5d", "ret_20d", "adj_close", "qfq_factor", "amt_yi",
        "float_mv_yi", "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_60d",
        "seal_ratio", "lhb_inst_net_yi", "margin_elig", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    sf = pq.read_table(SFC_PQ, columns=cols, filters=[("date", ">=", "2020-01-01"), ("date", "<=", max_dt)]).to_pandas()
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf.sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    sf_by_dt = {dt: g.reset_index(drop=True) for dt, g in sf.groupby("date", sort=False)}
    sf_20 = sf[sf["code6"].str.startswith(("300", "301", "688", "689"))].copy()
    sf_20_by_c6 = {c6: g.sort_values("date").reset_index(drop=True) for c6, g in sf_20.groupby("code6", sort=False)}
    all_dts = sorted(sf_by_dt.keys())
    ice_map = compute_ice_map(sf)
    sw2_by_c6, sw2_fb = load_sw2_pit_full(all_dts)

    # CSI1000 & Benchmarks
    c1k_p = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/csi1000_daily.json"
    c1k_map = {str(k)[:10]: float(v) for k, v in json.loads(c1k_p.read_text()).items()}
    if f20.RD049_IDX_CACHE.exists():
        rd_c1k = json.loads(f20.RD049_IDX_CACHE.read_text()).get("sh000852") or {}
        for k, v in rd_c1k.items():
            c1k_map[str(k)[:10]] = float(v["close"] if isinstance(v, dict) else v)
    c1k_s = pd.Series({k: v for k, v in c1k_map.items() if k <= max_dt}).sort_index()
    c1k_ma20 = c1k_s.rolling(20, min_periods=20).mean()
    c1k_below = (c1k_s < c1k_ma20).fillna(False).to_dict()

    idx_obj = json.loads(f20.IDX_CACHE.read_text())
    sz_s = pd.Series({str(k)[:10]: float(v) for k, v in (idx_obj.get("sz399107") or {}).items() if str(k)[:10] <= max_dt}).sort_index()
    sz_r3_map = sz_s.pct_change(3).fillna(0.0).to_dict()
    c3_s = pd.Series({str(k)[:10]: float(v) for k, v in (idx_obj.get("sh000300") or {}).items() if str(k)[:10] <= max_dt}).sort_index()
    c3_ret_map = c3_s.pct_change().fillna(0.0).to_dict()

    # Fund, Top50PM, ZSXQ, Margin, ABN spaces, Attention
    fh = pq.read_table(f20.FUND_HOLD_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"]).to_pandas()
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["rpt"] = pd.to_datetime(fh["report_date"]).dt.strftime("%Y-%m-%d")
    fh["avail"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    fh_by_c6 = {c6: g.sort_values(["rpt", "avail"]) for c6, g in fh.groupby("c6", sort=False)}
    fh_full_by_c6 = {c6: g.sort_values(["avail", "rpt"]) for c6, g in fh[fh["rpt"].str[5:7].isin(["06", "12"])].groupby("c6", sort=False)}

    t50 = pq.read_table(f20.TOP50_PM_PQ, columns=["pool_type", "report_date", "pit_avail_date", "stock_code", "n_top_pm_hold"]).to_pandas()
    t50 = t50[t50["pool_type"] == "prev_year_top50_pit"].copy()
    t50["c6"] = t50["stock_code"].astype(str).str[:6].str.zfill(6)
    t50["rpt"] = pd.to_datetime(t50["report_date"]).dt.strftime("%Y-%m-%d")
    t50["avail"] = pd.to_datetime(t50["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    t50_by_c6 = {c6: g.sort_values(["rpt", "avail"]) for c6, g in t50.groupby("c6", sort=False)}

    zs = pq.read_table(f20.ZSXQ_STK_PQ, columns=["trade_date", "code6", "eod_indep_cnt", "eod_repeat_ratio"], filters=[("trade_date", ">=", "2025-01-01"), ("trade_date", "<=", max_dt)]).to_pandas()
    zs["dt"] = zs["trade_date"].astype(str).str[:10]
    zs["c6"] = zs["code6"].astype(str).str.zfill(6)
    zs["sol"] = ((zs["eod_indep_cnt"].fillna(0) >= 1) & (zs["eod_repeat_ratio"].fillna(1.0) <= 0.5)).astype(np.int32)
    zs_by_c6 = {c6: (g["dt"].to_numpy(), g["sol"].to_numpy()) for c6, g in zs.sort_values(["c6", "dt"]).groupby("c6", sort=False)}

    w1 = pd.read_parquet(f20.ZSXQ_IND_PQ, columns=["dt", "layer", "industry", "ind_msg_cnt", "ind_money_confirm_5d", "spiral_break_flag"])
    w1 = w1[w1["layer"] == "KPL_THEME"].sort_values(["industry", "dt"]).reset_index(drop=True)
    w1["kpl_msg_20d_sum"] = w1.groupby("industry", sort=False)["ind_msg_cnt"].rolling(20, min_periods=1).sum().reset_index(level=0, drop=True)
    w1_kpl_by_dt: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in w1.itertuples(index=False):
        v = float(r.ind_money_confirm_5d) if pd.notna(r.ind_money_confirm_5d) else 0.0
        w1_kpl_by_dt[str(r.dt)[:10]][str(r.industry)] = {
            "zsxq_mon_5d": v, "kpl_ind_money_confirm_5d": v,
            "kpl_spiral_break_flag": bool(r.spiral_break_flag) if pd.notna(r.spiral_break_flag) else False,
            "kpl_msg_20d_sum": float(r.kpl_msg_20d_sum or 0.0),
        }

    zt = pq.read_table(f20.ZSXQ_THM_PQ, columns=["trade_date", "theme_layer", "theme_name", "eod_indep_cnt", "t2_amt_share_2d_chg", "t2_spiral_break_alert"], filters=[("trade_date", ">", "2026-12-03"), ("trade_date", "<=", max_dt)]).to_pandas()
    zt["dt"] = zt["trade_date"].astype(str).str[:10]
    for r in zt[zt["theme_layer"].isin(["SW2", "SUB_THEME"])].itertuples(index=False):
        v = float(r.t2_amt_share_2d_chg or 0.0) if pd.notna(r.t2_amt_share_2d_chg) else 0.0
        w1_kpl_by_dt[str(r.dt)][str(r.theme_name)] = {
            "zsxq_mon_5d": v, "kpl_ind_money_confirm_5d": v,
            "kpl_spiral_break_flag": bool(r.t2_spiral_break_alert) if pd.notna(r.t2_spiral_break_alert) else False,
            "kpl_msg_20d_sum": float(r.eod_indep_cnt or 0.0),
        }

    hn = pq.read_table(SIM / "data/attention_pit/holder_num_pit_2021_2026.parquet", columns=["code6", "pit_avail_date", "end_date", "holder_num_chg_pct"]).to_pandas()
    hn["c6"] = hn["code6"].astype(str).str[-6:].str.zfill(6)
    hn["av"] = hn["pit_avail_date"].astype(str).str[:10]
    hn["ed"] = hn["end_date"].astype(str).str[:10]
    hn_by_c6 = {c6: g.sort_values(["ed", "av"]) for c6, g in hn.groupby("c6", sort=False)}

    br = pq.read_table(SIM / "data/a_broker_reports_5y_pit.parquet", columns=["publish_date", "code", "org_name"]).to_pandas()
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str[-6:].str.zfill(6)
    br["pd_s"] = br["publish_date"].astype(str).str[:10]
    br_by_c6 = {c6: (g["pd_s"].to_numpy(), g["org_name"].astype(str).to_numpy()) for c6, g in br.sort_values(["c6", "pd_s"]).groupby("c6", sort=False)}

    abn_sp = pq.read_table(ABN_SP_PQ, columns=["date", "code6", "sp10", "sp30"], filters=[("date", ">=", "2021-01-01"), ("date", "<=", max_dt)]).to_pandas()
    abn_sp["date"] = abn_sp["date"].astype(str).str[:10]
    abn_sp["code6"] = abn_sp["code6"].astype(str).str.zfill(6)
    abn_map = {(r.date, r.code6): (float(r.sp10), float(r.sp30)) for r in abn_sp.itertuples(index=False)}
    w3a = pickle.load(open(W3A_PKL, "rb"))
    for r in w3a["abn_full"].itertuples(index=False):
        if pd.notna(r.space_10d100_t1) and pd.notna(r.space_30d200_t1):
            abn_map[(str(r.sig_date)[:10], str(r.code6).zfill(6))] = (float(r.space_10d100_t1), float(r.space_30d200_t1))

    seesaw_by_dt = compute_seesaw_5y(sf, all_dts, c3_ret_map)
    s5_c = pickle.load(open(S5_CACHE, "rb"))
    s6_c = pickle.load(open(S6_CACHE, "rb"))
    mkt_amt_t = {str(k)[:10]: float(v) for k, v in {**s5_c["mkt_amt_t"], **s6_c["mkt_amt_t"]}.items()}

    auth_pq = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
    au = pq.read_table(auth_pq, columns=["date", "code6", "mainop_match_rev_pct"], filters=[("mainop_match_rev_pct", ">", 0.0)]).to_pandas()
    au["c6"] = au["code6"].astype(str).str.zfill(6)
    au = au[au["c6"].str.startswith(("300", "301", "688", "689"))]
    e02_pos_map = {(str(r.date)[:10], str(r.c6)): float(r.mainop_match_rev_pct) for r in au.itertuples(index=False)}

    return {
        "sf": sf, "sf_by_dt": sf_by_dt, "sf_20_by_c6": sf_20_by_c6, "all_dts": all_dts,
        "kpl_raw": load_kpl_all(), "ice_map": ice_map, "sw2_by_c6": sw2_by_c6, "sw2_fb": sw2_fb,
        "c1k_below": c1k_below, "sz_r3_map": sz_r3_map, "c3_ret_map": c3_ret_map,
        "fh_by_c6": fh_by_c6, "fh_full_by_c6": fh_full_by_c6, "t50_by_c6": t50_by_c6,
        "zs_by_c6": zs_by_c6, "w1_kpl_by_dt": w1_kpl_by_dt,
        "collision_set": f20._load_zsxq_collision_set(), "overseas_set": f20._load_overseas_chain_set(),
        "hn_by_c6": hn_by_c6, "br_by_c6": br_by_c6, "abn_map": abn_map,
        "seesaw_by_dt": seesaw_by_dt, "mkt_amt_t": mkt_amt_t, "e02_pos_map": e02_pos_map,
    }
