#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_universe_builder.py — Reconstruct pre-filtered 20cm candidates (halt>=16, B2, A1..A4, tox90, L2 inst<0.8, Dec26)."""
from __future__ import annotations

import bisect
import datetime
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w3_gate_lib import (
    AUTH_PQ, QUAR, ROOT, SD_L1, SD_L2, SD_L4, SFC_PQ, SIM, THR_L1, pwl, sim_20cm_exit_row,
)
import fast_20cm_ranglu_today as f20
import s44_rules_engine as eng

W1_IND_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet"
CSI1000_JSON = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/csi1000_daily.json"
IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
RD049_IDX = SIM / "data/rd049_index_kline_cache.json"
ZSXQ_STK_PQ = SIM / "data/feature_store/zsxq_stock_pit_features.parquet"
ZSXQ_THM_PQ = SIM / "data/feature_store/zsxq_theme_pit_features.parquet"
FUND_HOLD_PQ = SIM / "data/a_fund_holdings_pit_2015_2026.parquet"
TOP50_PM_PQ = SIM / "data/v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet"
MARGIN_PQ = SIM / "data/a_margin_pit_2015_2026.parquet"
HN_PQ = SIM / "data/attention_pit/holder_num_pit_2021_2026.parquet"
BROK_PQ = SIM / "data/a_broker_reports_5y_pit.parquet"
SW_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"


def load_pit_stores_5y() -> dict[str, Any]:
    """Load fast in-memory PIT lookups covering 2021-01-01 .. 2026-12-16."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "float_mv_yi",
        "real_free_mcap_yi", "ret_5d", "ret_20d", "is_zt", "is_yizi", "is_dt", "streak",
        "zt_cnt_60d", "seal_ratio", "lhb_inst_net_yi", "reg_risk_10d", "reg_letter_10d",
        "halt_10d", "zdjk_active", "tox_90d", "margin_elig",
    ]
    sf = pq.read_table(SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"])]).to_pandas()
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    all_dts = sorted(sf["date"].unique().tolist())
    prev_dt = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    nxt_dt = {all_dts[i]: all_dts[i + 1] for i in range(len(all_dts) - 1)}

    # Market aggregates on sig_date
    ns = sf[~sf["is_st"].eq(True)]
    s20_ns = ns[ns["mkt"] == "20cm"]
    s10_ns = ns[ns["mkt"] != "20cm"]
    mkt20_zt = s20_ns[s20_ns["is_zt"].eq(True)].groupby("date").size().to_dict()
    mkt10_zt = s10_ns[s10_ns["is_zt"].eq(True)].groupby("date").size().to_dict()
    mkt_amt_yi = ns.groupby("date")["amt_yi"].sum().to_dict()

    # 3d ice max
    shsz = ns.sort_values(["code6", "date"], kind="mergesort").copy()
    same_p = shsz["code6"] == shsz["code6"].shift(1)
    shsz["prev_lb"] = np.where(same_p, shsz["streak"].shift(1).fillna(0) >= 2, False)
    dm = shsz.groupby("date").agg(
        mkt_n=("code6", "count"),
        mkt_zt=("is_zt", "sum"),
        mkt_dt=("is_dt", "sum"),
        mkt_up=("ret", lambda s: (s.fillna(0.0) > 0.0).sum()),
    ).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_prev_lb_prem"] = shsz[shsz["prev_lb"]].groupby("date")["ret"].mean()
    ice_flag = (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0.0) < -0.015)
    st_arr, cur = [], 0
    for fl in ice_flag.fillna(False).astype(bool):
        cur = cur + 1 if fl else 0
        st_arr.append(cur)
    ice_3d_map = pd.Series(st_arr, index=dm.index).rolling(3, min_periods=1).max().astype(int).to_dict()

    # SW2 map (PIT clean, fallback latest)
    sw_df = pd.read_parquet(SW_PQ)
    sw_df["code"] = sw_df["code"].astype(str).str.zfill(6)
    sw_df = sw_df[sw_df["sw2"].notna()].sort_values(["code", "start_date"])
    sw2_static = dict(zip(sw_df.drop_duplicates("code", keep="last")["code"], sw_df.drop_duplicates("code", keep="last")["sw2"].astype(str)))

    # SW2 max streak per (sig_date, sw2)
    s_zt = ns[ns["is_zt"].eq(True)][["date", "code6", "streak"]].copy()
    s_zt["sw2"] = s_zt["code6"].map(sw2_static).fillna("")
    sw2_max_by_dt = s_zt[s_zt["sw2"] != ""].groupby(["date", "sw2"])["streak"].max().to_dict()

    # Index caches (sz399107, sh000300, sh000852)
    idx_obj = json.loads(IDX_CACHE.read_text(encoding="utf-8"))
    sz_pts = sorted((str(k)[:10], float(v)) for k, v in (idx_obj.get("sz399107") or {}).items() if v is not None)
    sz_r3 = {sz_pts[i][0]: (sz_pts[i][1] / sz_pts[i - 3][1] - 1.0 if sz_pts[i - 3][1] > 0 else 0.0) for i in range(3, len(sz_pts))}
    c3_map = {str(k)[:10]: float(v) for k, v in (idx_obj.get("sh000300") or {}).items() if v is not None}

    c1k_series = {str(k)[:10]: float(v) for k, v in json.loads(CSI1000_JSON.read_text(encoding="utf-8")).items()}
    if RD049_IDX.exists():
        r49 = json.loads(RD049_IDX.read_text(encoding="utf-8")).get("sh000852") or {}
        if isinstance(r49, dict):
            for k, v in r49.items():
                c1k_series[str(k)[:10]] = float(v["close"] if isinstance(v, dict) else v)
    c1k_pts = sorted(c1k_series.items())
    c1k_below = {c1k_pts[i][0]: (c1k_pts[i][1] < sum(x[1] for x in c1k_pts[i - 19 : i + 1]) / 20.0) for i in range(19, len(c1k_pts))}
    ov_set = f20._load_overseas_chain_set()

    # KPL plates
    kpl_dt_plates: dict[str, dict[str, list[str]]] = defaultdict(dict)
    kpl_dt_stk: dict[str, dict[str, str]] = defaultdict(dict)
    for fp in (f20.KPL_MERGED, f20.KPL_V2):
        if not fp.exists():
            continue
        with open(fp, encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                ds = str(obj.get("date", ""))[:10]
                for p in obj.get("plates", []):
                    pn = str(p.get("plate") or "").strip()
                    if not pn:
                        continue
                    stks = [str(s[0] if isinstance(s, (list, tuple)) and s else s).strip().split(".")[0].zfill(6) for s in (p.get("stocks") or [])]
                    if (fp == f20.KPL_V2 and (stks or pn not in kpl_dt_plates[ds])) or (pn not in kpl_dt_plates[ds]):
                        kpl_dt_plates[ds][pn] = stks
                        for c6 in stks:
                            if len(c6) == 6 and c6.isdigit() and c6 not in kpl_dt_stk[ds]:
                                kpl_dt_stk[ds][c6] = pn

    # W1_IND_PQ + ZSXQ_THM_PQ for mon5
    mon5_map: dict[tuple[str, str], float] = {}
    spb_map: dict[tuple[str, str], bool] = {}
    msg20_map: dict[tuple[str, str], float] = {}
    if W1_IND_PQ.exists():
        w1 = pd.read_parquet(W1_IND_PQ, columns=["dt", "layer", "industry", "ind_msg_cnt", "ind_money_confirm_5d", "spiral_break_flag"])
        w1 = w1[w1["layer"] == "KPL_THEME"].sort_values(["industry", "dt"]).reset_index(drop=True)
        w1["msg20"] = w1.groupby("industry", sort=False)["ind_msg_cnt"].rolling(20, min_periods=1).sum().reset_index(level=0, drop=True)
        for r in w1.itertuples(index=False):
            k = (str(r.dt)[:10], str(r.industry))
            mon5_map[k] = float(r.ind_money_confirm_5d) if pd.notna(r.ind_money_confirm_5d) else 0.0
            spb_map[k] = bool(r.spiral_break_flag) if pd.notna(r.spiral_break_flag) else False
            msg20_map[k] = float(r.msg20 or 0.0)

    # Margin PIT
    mg = pq.read_table(MARGIN_PQ, columns=["date", "pit_avail_date", "code"]).to_pandas()
    mg["date"] = mg["date"].astype(str).str[:10]
    mg["av"] = mg["pit_avail_date"].astype(str).str[:10]
    mg["c6"] = mg["code"].astype(str).str.zfill(6)
    mg_by_dt = {d: set(g["c6"]) for d, g in mg[mg["av"] <= mg["date"]].groupby("date", sort=False)}
    mg_full_dts = sorted(d for d, s in mg_by_dt.items() if len(s) >= 1800)

    # Fund holdings (full + all)
    fh = pq.read_table(FUND_HOLD_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt"]).to_pandas()
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["rpt"] = pd.to_datetime(fh["report_date"]).dt.strftime("%Y-%m-%d")
    fh["av"] = pd.to_datetime(fh["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    fh["is_full"] = fh["rpt"].str[5:7].isin(["06", "12"])
    fh_by_c6 = {c6: g.sort_values(["rpt", "av"]) for c6, g in fh.groupby("c6", sort=False)}
    fh_full_by_c6 = {c6: g.sort_values(["av", "rpt"]) for c6, g in fh[fh["is_full"]].groupby("c6", sort=False)}

    t50 = pq.read_table(TOP50_PM_PQ, columns=["pool_type", "report_date", "pit_avail_date", "stock_code", "n_top_pm_hold"]).to_pandas()
    t50 = t50[t50["pool_type"] == "prev_year_top50_pit"].copy()
    t50["c6"] = t50["stock_code"].astype(str).str[:6].str.zfill(6)
    t50["rpt"] = pd.to_datetime(t50["report_date"]).dt.strftime("%Y-%m-%d")
    t50["av"] = pd.to_datetime(t50["pit_avail_date"]).dt.strftime("%Y-%m-%d")
    t50_by_c6 = {c6: g.sort_values(["rpt", "av"]) for c6, g in t50.groupby("c6", sort=False)}

    # Authenticity mainop_match_rev_pct for S5 G1_E02_L4
    auth = pq.read_table(AUTH_PQ, columns=["date", "code6", "mainop_match_rev_pct"]).to_pandas()
    auth["date"] = auth["date"].astype(str).str[:10]
    auth["code6"] = auth["code6"].astype(str).str.zfill(6)
    e02_map = dict(zip(zip(auth["date"], auth["code6"]), auth["mainop_match_rev_pct"].astype(float)))

    return {
        "sf": sf, "all_dts": all_dts, "prev_dt": prev_dt, "nxt_dt": nxt_dt,
        "mkt20_zt": mkt20_zt, "mkt10_zt": mkt10_zt, "mkt_amt_yi": mkt_amt_yi,
        "ice_3d_map": ice_3d_map, "sw2_static": sw2_static, "sw2_max_by_dt": sw2_max_by_dt,
        "sz_r3": sz_r3, "c3_map": c3_map, "c1k_below": c1k_below, "ov_set": ov_set,
        "kpl_dt_plates": kpl_dt_plates, "kpl_dt_stk": kpl_dt_stk, "kpl_cal": sorted(kpl_dt_plates.keys()),
        "mon5_map": mon5_map, "spb_map": spb_map, "msg20_map": msg20_map,
        "mg_by_dt": mg_by_dt, "mg_full_dts": mg_full_dts,
        "fh_by_c6": fh_by_c6, "fh_full_by_c6": fh_full_by_c6, "t50_by_c6": t50_by_c6,
        "e02_map": e02_map,
    }


def query_margin_elig(st: dict[str, Any], sd: str, bd: str, c6: str, sfc_me: Any) -> bool:
    idx = bisect.bisect_right(st["mg_full_dts"], sd) - 1
    if idx >= 0:
        as_of = st["mg_full_dts"][idx]
        if (datetime.date.fromisoformat(sd) - datetime.date.fromisoformat(as_of)).days <= 10:
            return c6 in st["mg_by_dt"][as_of]
    return bool(sfc_me) if pd.notna(sfc_me) else False


def query_full_fund_cnt(st: dict[str, Any], sd: str, c6: str) -> float:
    g = st["fh_full_by_c6"].get(c6)
    if g is None or g.empty:
        return 0.0
    sub = g[g["av"] < sd]
    return float(sub["fund_cnt"].iloc[-1]) if not sub.empty and pd.notna(sub["fund_cnt"].iloc[-1]) else 0.0


def query_kpl_act5_mon5(st: dict[str, Any], sd: str, c6: str) -> tuple[str, float, float, bool, float]:
    pn = st["kpl_dt_stk"].get(sd, {}).get(c6, "")
    if not pn:
        return "", 0.0, 0.0, False, 0.0
    kcal = st["kpl_cal"]
    j = bisect.bisect_right(kcal, sd) - 1
    act5 = 0.0
    if j >= 0:
        for dk in kcal[max(0, j - 4) : j + 1]:
            if len(st["kpl_dt_plates"].get(dk, {}).get(pn, [])) > 0:
                act5 += 1.0
    mon5 = st["mon5_map"].get((sd, pn), 0.0) if sd >= "2025-02-12" else 0.0
    spb = st["spb_map"].get((sd, pn), False) if sd >= "2025-02-12" else False
    msg20 = st["msg20_map"].get((sd, pn), 0.0) if sd >= "2025-02-12" else 0.0
    return pn, act5, mon5, spb, msg20


def compute_b1_250_batch(sf_20: pd.DataFrame, pairs: list[tuple[str, str]]) -> dict[tuple[str, str], int]:
    need: dict[str, set[str]] = defaultdict(set)
    for sd, c6 in pairs:
        need[str(c6).zfill(6)].add(str(sd)[:10])
    out: dict[tuple[str, str], int] = {}
    for c6, sds in need.items():
        g = sf_20[sf_20["code6"] == c6].sort_values("date")
        if g.empty:
            continue
        dts = g["date"].to_numpy()
        d2i = {str(d): i for i, d in enumerate(dts)}
        ac = g["adj_close"].to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        r20 = g["ret_20d"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        m = len(dts)
        pac = np.empty(m, dtype=float)
        pac[0] = ac[0] / (1.0 + ret[0]) if (1.0 + ret[0]) > 0 else ac[0]
        pac[1:] = ac[:-1]
        sp_thr = 0.15 if c6.startswith(("30", "688", "689")) else 0.095
        r20_p = np.zeros(m, dtype=float)
        r20_p[1:] = r20[:-1]
        iso = (is_zt | (ret >= sp_thr)) & (r20_p < 0.25) & (stk <= 2)
        for sd in sds:
            pos = d2i.get(sd, -1)
            if pos < 1:
                out[(sd, c6)] = 0
                continue
            lo = max(1, pos - 250)
            c250, last_s = 0, -999
            for s in np.flatnonzero(iso[lo:pos]) + lo:
                if s - last_s < 8:
                    continue
                hi_u = min(pos + 1, s + 11)
                if hi_u <= s + 1 or ac[s] <= pac[s]:
                    continue
                sub_ac = ac[s + 1 : hi_u]
                if np.any((sub_ac > 0) & (sub_ac <= pac[s] + 0.30 * (ac[s] - pac[s]))):
                    c250 += 1
                    last_s = int(s)
            out[(sd, c6)] = c250
    return out


def _abn_single_pass_for_stock(
    dts: list[str], ac: list[float], ld: list[float], mi: list[int],
    imap_arr: list[float], target_pos: set[int],
) -> dict[int, tuple[float, float]]:
    max_p = max(target_pos)
    if max_p < 1:
        return {p: (100.0, 200.0) for p in target_pos}
    n = max_p + 1
    chain = [1.0] * n
    for t in range(1, n):
        vc, vp = imap_arr[mi[t]], imap_arr[mi[t] - 1]
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]
    f10 = f30 = 0
    sp10, sp30 = 100.0, 200.0
    res: dict[int, tuple[float, float]] = {}
    if 0 in target_pos:
        res[0] = (100.0, 200.0)
    for t in range(1, n):
        at = ac[t]
        if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
            f10 = f30 = t
            if t in target_pos:
                res[t] = (sp10, sp30)
            continue
        if mi[t] - mi[t - 1] > 1:
            if t - 1 > f10: f10 = t - 1
            if t - 1 > f30: f30 = t - 1
        ct = chain[t]
        is_tgt = t in target_pos

        lo10 = f10 if f10 > t - 10 else t - 10
        trig10_t = False
        if lo10 <= t - 1 and (is_tgt or at >= 1.45 * min(ac[lo10:t])):
            v10 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
            if v10 >= 100.0:
                trig10_t = True
                sp10 = 100.0 - v10
            elif is_tgt:
                ln10 = f10 if f10 > t - 9 else t - 9
                sp10 = min((ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln10, t + 1))
        if trig10_t:
            f10 = t

        lo30 = f30 if f30 > t - 30 else t - 30
        trig30_t = False
        if lo30 <= t - 1 and (is_tgt or at >= 2.25 * min(ac[lo30:t])):
            v30 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
            if v30 >= 200.0:
                trig30_t = True
                sp30 = 200.0 - v30
            elif is_tgt:
                ln30 = f30 if f30 > t - 29 else t - 29
                sp30 = min((ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
        if trig30_t:
            f30 = t
        if is_tgt:
            res[t] = (float(sp10), float(sp30))
    return res


def compute_abn_batch_pit(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], tuple[float, float]]:
    """Single-pass 4-index causal abnormal spaces by (sig_date, code6) matching s44_rules_engine."""
    if not pairs:
        return {}
    by_c6: dict[str, set[str]] = defaultdict(set)
    max_sd = "1900-01-01"
    for sd, c6 in pairs:
        sd_s, c6_s = str(sd)[:10], str(c6).zfill(6)
        by_c6[c6_s].add(sd_s)
        if sd_s > max_sd:
            max_sd = sd_s
    c_list = sorted(c for c in by_c6 if c[:2] in ("60", "00", "30", "68"))
    cal = eng.get_sfc_calendar(max_sd)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    bms = eng.load_four_indices_pit(max_sd)
    imaps = {k: [float(bms[k].get(d, 0.0)) for d in cal] for k in ("60", "00", "30", "68")}

    df = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "adj_close", "listed_days"],
        filters=[("date", "<=", max_sd), ("code6", "in", c_list)],
    ).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort")

    out: dict[tuple[str, str], tuple[float, float]] = {}
    for c6, grp in df.groupby("code6", sort=False):
        p2 = str(c6)[:2]
        dts = grp["date"].tolist()
        dt_pos = {d: i for i, d in enumerate(dts)}
        tgt_map = {dt_pos[sd_s]: sd_s for sd_s in by_c6.get(str(c6), ()) if sd_s in dt_pos}
        for sd_s in by_c6.get(str(c6), ()):
            if sd_s not in dt_pos:
                out[(sd_s, str(c6))] = (100.0, 200.0)
        if not tgt_map:
            continue
        res_pos = _abn_single_pass_for_stock(
            dts, grp["adj_close"].astype(float).tolist(), grp["listed_days"].astype(float).tolist(),
            [d2i_cal[d] for d in dts], imaps[p2], set(tgt_map.keys()),
        )
        for p, sd_s in tgt_map.items():
            out[(sd_s, str(c6))] = res_pos.get(p, (100.0, 200.0))
    return out


def compute_zdjk_batch(pairs: list[tuple[str, str]], nxt_dt: dict[str, str]) -> dict[tuple[str, str], bool]:
    by_sd: dict[str, set[str]] = {}
    out: dict[tuple[str, str], bool] = {}
    for sd, c6 in pairs:
        if sd < "2026-10-19":
            out[(sd, c6)] = False
            continue
        if sd not in by_sd:
            bd = nxt_dt.get(sd, sd)
            try:
                by_sd[sd] = set(eng.load_zdjk_pit(sd, bd).keys())
            except Exception:
                by_sd[sd] = set()
        out[(sd, c6)] = c6 in by_sd[sd]
    return out
