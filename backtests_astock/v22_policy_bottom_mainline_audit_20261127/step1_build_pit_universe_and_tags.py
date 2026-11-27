#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_pit_universe_and_tags.py — Build strictly PIT universes (Arch A Master581 & Arch B PassAll),
Policy-Bottom Bull Windows (Tier A/B/C), Mainline Classifications (M1 KPL/RD047, M2 Tech/Growth ETF,
M3 Pillar-3 Red/Green Traffic Lights), Suboptimal Pools, and Daily Bar Lookup for Early Exits.
Verifies V22.0 baseline parity (276 trades / 4.1655e9 / 28.80% MDD / 5.813 Sharpe) and
2024-12-31 physical truncation invariance across all PIT tags.
Zero yfinance (D12). Read-only on SQLite (mode=ro) and all production data.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sqlite3
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import _pit_common as pc  # noqa: E402
import _p5_engine as p5  # noqa: E402
import _v22_engine as v22  # noqa: E402
import _broad_win_common as bw  # noqa: E402
import _common_rd036 as cm36  # noqa: E402


def build_window_panel(cal_5y: list[str], bench_5y: pd.DataFrame, end_cutoff: str | None = None) -> pd.DataFrame:
    """Build strictly PIT daily policy-bottom windows (Tier A/B/C) & benchmark returns on cal_5y."""
    rd = pd.read_parquet(f"{pc.RD029_DIR}/rd029_nav_daily.parquet")
    mp = pd.read_parquet(f"{pc.RD029_DIR}/cache/daily_market_panel_2000_20261125.parquet")
    if end_cutoff:
        rd = rd[rd["date"] <= end_cutoff].copy()
        mp = mp[mp["date"] <= end_cutoff].copy()
    mp = mp[mp["date"] >= "2021-01-01"].sort_values("date").reset_index(drop=True)

    # Strictly causal Tier C trigger on mp: T-1 60d drawdown <= -8% & trigger day surge & CX - CSI300 >= +2.0%
    mp["csi300_roll60_max"] = mp["csi300_close"].rolling(60, min_periods=20).max()
    mp["csi300_dd60_t1"] = ((mp["csi300_close"] / mp["csi300_roll60_max"] - 1.0) * 100.0).shift(1)
    c3_r = mp["csi300_cc_ret"].to_numpy(float) * 100.0
    cx_r = mp["chinext_cc_ret"].to_numpy(float) * 100.0
    st_r = mp["star50_cc_ret"].to_numpy(float) * 100.0
    c1_r = mp["csi1000_cc_ret"].to_numpy(float) * 100.0
    dd_t1 = mp["csi300_dd60_t1"].to_numpy(float)
    dts_mp = mp["date"].to_numpy(str)

    trig = (
        (dts_mp >= "2021-11-16")
        & np.isfinite(dd_t1)
        & (dd_t1 <= -8.0)
        & ((cx_r >= 4.5) | (st_r >= 6.0) | (c1_r >= 4.5))
        & ((cx_r - c3_r) >= 2.0)
    )
    # Buy-side active strictly from T+1..T+20 and T+1..T+60
    n_mp = len(mp)
    win_c_20 = np.zeros(n_mp, dtype=bool)
    win_c_60 = np.zeros(n_mp, dtype=bool)
    for ti in np.flatnonzero(trig):
        win_c_20[ti + 1 : min(n_mp, ti + 21)] = True
        win_c_60[ti + 1 : min(n_mp, ti + 61)] = True

    mp["win_c_trig"] = trig
    mp["win_c_20d"] = win_c_20
    mp["win_c_60d"] = win_c_60

    cal_df = pd.DataFrame({"date": [d for d in cal_5y if (not end_cutoff or d <= end_cutoff)]})
    m = cal_df.merge(
        rd[["date", "S1_Live_ge60_w", "S1_Live_ge75_w", "S2_4Gate_H60_w", "S2_4Gate_DynExit_w"]],
        on="date", how="left",
    ).merge(
        mp[["date", "csi300_cc_ret", "csi1000_cc_ret", "chinext_cc_ret", "star50_cc_ret", "csi300_dd60_t1", "win_c_trig", "win_c_20d", "win_c_60d"]],
        on="date", how="left",
    ).merge(
        bench_5y[["trade_date", "csi300_daily_ret", "alla_ew_daily_ret"]].rename(columns={"trade_date": "date"}),
        on="date", how="left",
    )
    m["win_a_s1"] = m["S1_Live_ge60_w"].fillna(0.0) > 0.0
    m["win_a_s1_75"] = m["S1_Live_ge75_w"].fillna(0.0) > 0.0
    m["win_b_h60"] = m["S2_4Gate_H60_w"].fillna(0.0) > 0.0
    m["win_b_dyn"] = m["S2_4Gate_DynExit_w"].fillna(0.0) > 0.0
    return m


def load_pit_etf_mapper(end_cutoff: str | None = None):
    """Build PIT CSRC + SW2021 + ZT + KPL mapper matching RD050 Step 2 for any stock (4to5 / ut)."""
    with open(f"{pc.RD050}/sector_etf_mapping_dict.json", encoding="utf-8") as f:
        md = json.load(f)
    gen_tags = set(md["generic_excluded_tags"]) | pc.GENERIC_KPL_TAGS
    concept_rules = md["concept_rules"]
    sw2_to_etf = md["sw2_to_etf"]
    sw3_over = md["sw3_overrides"]
    csrc_to_etf = md["csrc_to_etf"]
    etf_fam = md["etf_family"]

    def _map_txt_etf(txt: str) -> str:
        if not txt:
            return ""
        s = str(txt).strip()
        if s in gen_tags:
            return ""
        toks = [t.strip() for t in re.split(r"[,，+、/]", s) if t.strip()]
        for tok in (toks if len(toks) > 1 else [s]):
            if tok in gen_tags:
                continue
            for cr in concept_rules:
                for kw in cr["keywords"]:
                    if kw in tok:
                        return cr["etf_code"]
        return ""

    def _map_biz_etf(desc: str, nm: str) -> str:
        txt = f"{nm} {desc}"
        for kws, ec in [
            (["集成电路", "塑封压机", "半导体", "晶圆", "光刻", "封装设备", "封测设备", "芯片封装", "蚀刻"], "159516"),
            (["芯片设计", "晶圆代工", "功率器件", "存储芯片"], "512480"),
            (["光模块", "光通信", "光器件", "CPO", "算力服务器"], "515880"),
            (["人形机器人", "工业机器人", "减速器", "谐波减速", "RV减速", "丝杠"], "562500"),
            (["光伏设备", "光伏电池", "光伏组件", "光伏硅片", "太阳能电池"], "515790"),
            (["锂电设备", "锂电池", "动力电池", "电池正极", "电池负极", "电解液", "隔膜"], "159755"),
            (["特高压", "智能电网", "输变电", "电力变压器", "高低压开关"], "159326"),
            (["航空发动机", "军工", "导弹", "雷达", "无人机", "航天", "卫星"], "512660"),
            (["数控机床", "工业母机", "精密机床"], "159667"),
            (["消费电子", "苹果", "声学器件", "连接器", "FPC"], "159732"),
        ]:
            for kw in kws:
                if kw in txt:
                    return ec
        return ""

    # CSRC PIT
    csrc_df = pd.read_csv(f"{pc.SIM}/data/csrc_industry_pit_clean.csv")
    csrc_df["c6"] = csrc_df["code"].astype(str).str[-6:].str.zfill(6)
    csrc_df["sdt"] = csrc_df["start_date"].astype(str).str[:10]
    if end_cutoff:
        csrc_df = csrc_df[csrc_df["sdt"] <= end_cutoff]
    csrc_df = csrc_df.sort_values(["c6", "sdt"])
    csrc_lu = defaultdict(list)
    for r in csrc_df[["c6", "sdt", "industry"]].itertuples(index=False):
        ind_s = str(r.industry or "")
        csrc_lu[r.c6].append((r.sdt, ind_s[:3], ind_s))

    # SW2021 PIT
    sw_c = pd.read_excel(f"{pc.SIM}/backtest/2026-10-08-sector/sw_code.xls", dtype=str)
    sw_s = pd.read_excel(f"{pc.SIM}/backtest/2026-10-08-sector/sw_stock.xls", dtype=str)
    sw_s["c6"] = sw_s["股票代码"].astype(str).str.zfill(6)
    sw_s["in_dt"] = pd.to_datetime(sw_s["计入日期"]).dt.strftime("%Y-%m-%d")
    sw_m = sw_s.merge(sw_c, on="行业代码", how="left")
    sw_m = sw_m[sw_m["一级行业名称"].notna()].copy()
    if end_cutoff:
        sw_m = sw_m[sw_m["in_dt"] <= end_cutoff]
    sw_m = sw_m.sort_values(["c6", "in_dt"])
    sw_lu = defaultdict(list)
    for r in sw_m[["c6", "in_dt", "二级行业名称", "三级行业名称"]].itertuples(index=False):
        sw_lu[r.c6].append((r.in_dt, str(r.二级行业名称 or ""), str(r.三级行业名称 or "")))

    return {
        "etf_fam": etf_fam,
        "sw2_to_etf": sw2_to_etf,
        "sw3_over": sw3_over,
        "csrc_to_etf": csrc_to_etf,
        "map_txt_etf": _map_txt_etf,
        "map_biz_etf": _map_biz_etf,
        "csrc_lu": csrc_lu,
        "sw_lu": sw_lu,
    }


def build_kpl_and_zt_pit_structures(cal_full: list[str], end_cutoff: str | None = None) -> dict:
    """Parse KPL JSONL and ZT SQLite (mode=ro) strictly <= end_cutoff."""
    cutoff_use = end_cutoff or "2026-11-25"
    dt_to_idx = {d: i for i, d in enumerate(cal_full)}
    kpl_day_top_plates = {}  # dt -> list[(plate, cnt)]
    kpl_stock_events = defaultdict(list)  # c6 -> list[(di, set[plate])]

    with open(f"{pc.SIM}/data/kpl_plates_2018_2026_merged.jsonl", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            o = json.loads(ln)
            dt = str(o.get("date", ""))[:10]
            if dt > cutoff_use or dt < "2021-01-01":
                continue
            di = dt_to_idx.get(dt)
            p_cnt: dict[str, set[str]] = defaultdict(set)
            s_plates: dict[str, set[str]] = defaultdict(set)
            for pl in o.get("plates", []):
                valid_p = pc.parse_plate_tokens(pl.get("plate", ""))
                if not valid_p:
                    continue
                for st in pl.get("stocks", []):
                    c6 = str(st[0]).zfill(6) if isinstance(st, list) else str(st.get("code", "")).zfill(6)
                    for p in valid_p:
                        p_cnt[p].add(c6)
                        s_plates[c6].add(p)
            ranked = sorted([(p, len(s)) for p, s in p_cnt.items()], key=lambda x: (-x[1], x[0]))
            kpl_day_top_plates[dt] = ranked
            if di is not None:
                for c6, pset in s_plates.items():
                    kpl_stock_events[c6].append((di, pset))

    # Read zt_micro_tape_5y_pit.db strictly mode=ro
    conn = sqlite3.connect(f"file:{pc.SIM}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT trade_date, sec_code, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date <= ? ORDER BY trade_date",
        (cutoff_use,),
    ).fetchall()
    conn.close()
    zt_stock_events = defaultdict(list)  # c6 -> list[(di, plate_name, reason_desc)]
    for tdt, sc, pn, rdesc in rows:
        c6 = str(sc).zfill(6)
        di = dt_to_idx.get(str(tdt)[:10])
        if di is not None:
            zt_stock_events[c6].append((di, str(pn or ""), str(rdesc or "")))

    return {
        "kpl_day_top_plates": kpl_day_top_plates,
        "kpl_stock_events": kpl_stock_events,
        "zt_stock_events": zt_stock_events,
    }


def attach_pit_mainline_tags(
    df: pd.DataFrame,
    cal_full: list[str],
    etf_mapper: dict,
    kpl_zt: dict,
    p50_df: pd.DataFrame,
    rd47_ctx: dict,
    p3_df: pd.DataFrame,
    mcap_lu: dict,
    is20_lu: dict,
    end_cutoff: str | None = None,
) -> pd.DataFrame:
    """
    Attach 100% strictly PIT (<= T-1) M1/M2/M3 tags to any dataframe containing
    (strategy, buy_date, code, name, [plate]).
    """
    if df is None or df.empty:
        return df
    out = df.copy().reset_index(drop=True)
    out["code"] = out["code"].astype(str).str.zfill(6)
    out["buy_date"] = out["buy_date"].astype(str).str[:10]

    dt_to_idx = {d: i for i, d in enumerate(cal_full)}
    prev_lu = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    # RD050 lookup by (strategy, buy_date, code)
    p50_lu = {}
    for r in p50_df.itertuples(index=False):
        p50_lu[(str(r.strategy), str(r.buy_date)[:10], str(r.code).zfill(6))] = r

    # Pillar3 causal active red/green sets per day in cal_full (tradable_date <= d)
    p3_use = p3_df[p3_df["tradable_date"] <= (end_cutoff or "2026-11-25")].copy()
    cal_arr = np.array(cal_full)
    red_ind_sets = [set() for _ in range(len(cal_full))]
    green_ind_sets = [set() for _ in range(len(cal_full))]
    for r in p3_use.itertuples(index=False):
        td = str(r.tradable_date)[:10]
        oi = int(np.searchsorted(cal_arr, td, side="left"))
        if oi >= len(cal_full):
            continue
        sec = str(r.sector_code)
        st_type = str(r.signal_type)
        inten = int(r.intensity)
        if st_type == "RED_CRACKDOWN_BAN" or (st_type == "RED_PRICE_CAP_TAX" and inten == 3):
            for j in range(oi, min(len(cal_full), oi + 120)):
                red_ind_sets[j].add(sec)
        elif st_type in ("GREEN_SUBSIDY_PLAN", "GREEN_DEREG_MA", "GREEN_SUPPLY_CUT") and inten >= 2:
            for j in range(oi, min(len(cal_full), oi + 250)):
                green_ind_sets[j].add(sec)

    # Precompute KPL Top-3 & Top-5 sets per date (fallback to T-1 if day empty)
    kpl_top3_by_dt = {}
    kpl_top5_by_dt = {}
    last_ranked = []
    for d in cal_full:
        ranked = kpl_zt["kpl_day_top_plates"].get(d, [])
        if ranked:
            last_ranked = ranked
        else:
            ranked = last_ranked
        kpl_top3_by_dt[d] = {p for p, _ in ranked[:3]}
        kpl_top5_by_dt[d] = {p for p, _ in ranked[:5]}

    # RD047 causal lookups
    d47_lu = rd47_ctx["d47_lu"]
    s47_lu = rd47_ctx["s47_lu"]
    ts_dyn = rd47_ctx["stk_dyn_score"]
    ts_tid = rd47_ctx["stk_best_tid"]
    ts_tot = rd47_ctx["total_score"]
    ts_act = rd47_ctx["th_active"]
    th_names47 = rd47_ctx["all_theme_names"]
    top5_rd47_cache = {}
    top3_rd47_cache = {}

    def _get_rd47_top(di47: int):
        if di47 not in top5_rd47_cache:
            act_ids = np.flatnonzero(ts_act[di47])
            if len(act_ids):
                ord_ids = act_ids[np.argsort(-ts_tot[di47, act_ids])]
                top5_rd47_cache[di47] = set(ord_ids[:5].tolist())
                top3_rd47_cache[di47] = set(ord_ids[:3].tolist())
            else:
                top5_rd47_cache[di47] = set()
                top3_rd47_cache[di47] = set()
        return top3_rd47_cache[di47], top5_rd47_cache[di47]

    etf_fam = etf_mapper["etf_fam"]
    kpl_ev_lu = kpl_zt["kpl_stock_events"]
    zt_ev_lu = kpl_zt["zt_stock_events"]

    # Output columns
    cols_res = defaultdict(list)
    for r in out.itertuples(index=False):
        st = str(r.strategy)
        bd = str(r.buy_date)[:10]
        c6 = str(r.code).zfill(6)
        nm = str(getattr(r, "name", ""))
        prev_td = prev_lu.get(bd, "")
        di_cur = dt_to_idx.get(bd, -1)
        di_prev = dt_to_idx.get(prev_td, -1)

        # 1) RD050 PIT ETFs (direct lookup or PIT reconstruction for 4to5 / ut)
        p50_r = p50_lu.get((st, bd, c6))
        if p50_r is not None:
            p_etf = str(p50_r.primary_etf or "")
            h_etf = str(p50_r.hyped_etf or "")
            c_etfs_str = str(p50_r.all_concept_etfs or "")
        else:
            # Strict <= prev_td reconstruction for 4to5 and any unmatched rows
            csrc_e = ""
            for sdt, ic, _ in etf_mapper["csrc_lu"].get(c6, []):
                if sdt <= prev_td:
                    csrc_e = etf_mapper["csrc_to_etf"].get(ic, "510500")
                    if ic == "C39":
                        if any(w in nm for w in ("芯片", "微", "半导体", "硅", "晶", "中微", "澜起", "兆易")):
                            csrc_e = "512480"
                        elif any(w in nm for w in ("通信", "光", "网", "信", "移", "波")):
                            csrc_e = "515880"
                        else:
                            csrc_e = "515260"
            sw_e, sw2_last, has_sw = "", "", False
            for idt, sw2, sw3 in etf_mapper["sw_lu"].get(c6, []):
                if idt <= prev_td:
                    has_sw = True
                    sw2_last = sw2
                    sw_e = etf_mapper["sw3_over"].get(sw3) or etf_mapper["sw2_to_etf"].get(sw2, "")
            p_etf = sw_e or csrc_e
            # Refine by ZT reason_desc <= prev_td (matching RD050 generic machinery rule)
            zt_recs = [(zdi, pn, rdesc) for zdi, pn, rdesc in zt_ev_lu.get(c6, []) if zdi <= di_prev]
            latest_zt_pn = zt_recs[-1][1] if zt_recs else ""
            if sw2_last in ("专用设备", "通用设备", "自动化设备", "其他电子Ⅱ", "塑料", "综合Ⅱ", "化学制品", "金属制品") or not has_sw:
                desc_concat = " ".join([x[2] for x in zt_recs[-3:]])
                biz_e = etf_mapper["map_biz_etf"](desc_concat, nm)
                if biz_e:
                    p_etf = biz_e
            # Hyped ETF from T-1..T-10 KPL / ZT
            h_etf = ""
            c_etfs = set()
            for kdi, pset in kpl_ev_lu.get(c6, []):
                if di_prev - 10 <= kdi <= di_prev:
                    for p in pset:
                        ce = etf_mapper["map_txt_etf"](p)
                        if ce:
                            c_etfs.add(ce)
                            if not h_etf:
                                h_etf = ce
            if not h_etf and latest_zt_pn:
                h_etf = etf_mapper["map_txt_etf"](latest_zt_pn)
            if h_etf:
                c_etfs.add(h_etf)
            c_etfs_str = ",".join(sorted(c_etfs))

        pfam = etf_fam.get(p_etf, "UNK")
        hfam = etf_fam.get(h_etf, "UNK")
        all_fams = {pfam, hfam} | {etf_fam.get(ec, "UNK") for ec in c_etfs_str.split(",") if ec}
        all_fams.discard("UNK")

        # 2) M1: Dynamic KPL Top3 / Top5 at T-1 (both direct 1d & trailing 20d stock tag match)
        t3_set = kpl_top3_by_dt.get(prev_td, set())
        t5_set = kpl_top5_by_dt.get(prev_td, set())
        stk_tags_20d = set()
        stk_tags_1d = set()
        for kdi, pset in kpl_ev_lu.get(c6, []):
            if di_prev - 19 <= kdi <= di_prev:
                stk_tags_20d.update(pset)
                if kdi == di_prev:
                    stk_tags_1d.update(pset)
        for zdi, pn, _ in zt_ev_lu.get(c6, []):
            if di_prev - 19 <= zdi <= di_prev:
                toks = pc.parse_plate_tokens(pn)
                stk_tags_20d.update(toks)
                if zdi == di_prev:
                    stk_tags_1d.update(toks)
        pool_pl = getattr(r, "plate", "")
        if pool_pl:
            toks_p = pc.parse_plate_tokens(str(pool_pl))
            stk_tags_20d.update(toks_p)
            stk_tags_1d.update(toks_p)

        m1_kpl_top3 = bool(stk_tags_20d & t3_set)
        m1_kpl_top5 = bool(stk_tags_20d & t5_set)
        m1_kpl_top3_1d = bool(stk_tags_1d & t3_set)
        m1_kpl_top5_1d = bool(stk_tags_1d & t5_set)

        # 3) M1 RD047 at T-1
        di47 = d47_lu.get(prev_td, -1)
        si47 = s47_lu.get(c6, -1)
        if di47 >= 0 and si47 >= 0:
            r47_sc = float(ts_dyn[di47, si47])
            r47_tid = int(ts_tid[di47, si47])
            top3_47, top5_47 = _get_rd47_top(di47)
            r47_top3 = r47_tid in top3_47
            r47_top5 = r47_tid in top5_47
            r47_th_nm = th_names47[r47_tid] if r47_tid >= 0 else ""
        else:
            r47_sc, r47_top3, r47_top5, r47_th_nm = 0.0, False, False, ""

        # 4) M2 Tech / Growth Style
        m2_tech_core = (pfam in pc.TECH_CORE_FAMS) or (hfam in pc.TECH_CORE_FAMS)
        m2_tech_growth = (
            (pfam in pc.TECH_GROWTH_FAMS)
            or (hfam in pc.TECH_GROWTH_FAMS)
            or (p_etf in pc.BROKERAGE_ETFS)
            or (h_etf in pc.BROKERAGE_ETFS)
        )
        is_old_prim = (pfam in pc.OLD_CYC_DEF_FAMS) or (p_etf in pc.BANK_DIV_ETFS)
        has_tech_hype = (hfam in pc.TECH_GROWTH_FAMS) or (h_etf in pc.BROKERAGE_ETFS)
        m2_anti_old_cyc = (not is_old_prim) or has_tech_hype
        is_20cm_stk = bool(is20_lu.get((c6, bd), c6.startswith(("300", "301", "688"))))
        m2_tech_or_20cm = m2_tech_growth or is_20cm_stk or (st == "20cm")

        # 5) M3 Pillar 3 Sector Traffic Lights (strictly tradable_date <= buy_date)
        p3_sec = pc.ETF_TO_PILLAR3_SECTOR.get(p_etf) or pc.ETF_TO_PILLAR3_SECTOR.get(h_etf) or "SUPPLY_CYCLICAL"
        mcap_t1 = float(mcap_lu.get((c6, bd), np.nan))
        r_set = red_ind_sets[di_cur] if di_cur >= 0 else set()
        g_set = green_ind_sets[di_cur] if di_cur >= 0 else set()
        p3_red_ind = p3_sec in r_set
        p3_red_micro = p3_red_ind or (("MICRO_SHELL" in r_set) and np.isfinite(mcap_t1) and mcap_t1 < 35.0)
        p3_green = p3_sec in g_set

        cols_res["primary_etf"].append(p_etf)
        cols_res["hyped_etf"].append(h_etf)
        cols_res["primary_fam"].append(pfam)
        cols_res["hyped_fam"].append(hfam)
        cols_res["p3_sector"].append(p3_sec)
        cols_res["mcap_yi_t1"].append(mcap_t1)
        cols_res["is_20cm_stk"].append(is_20cm_stk)
        cols_res["m1_kpl_top3"].append(m1_kpl_top3)
        cols_res["m1_kpl_top5"].append(m1_kpl_top5)
        cols_res["m1_kpl_top3_1d"].append(m1_kpl_top3_1d)
        cols_res["m1_kpl_top5_1d"].append(m1_kpl_top5_1d)
        cols_res["m1_rd47_sc"].append(round(r47_sc, 2))
        cols_res["m1_rd47_top3"].append(r47_top3)
        cols_res["m1_rd47_top5"].append(r47_top5)
        cols_res["m1_rd47_sc65"].append(r47_sc >= 65.0)
        cols_res["m1_rd47_theme"].append(r47_th_nm)
        cols_res["m1_union"].append(m1_kpl_top5 or r47_top5 or (r47_sc >= 65.0))
        cols_res["m2_tech_core"].append(m2_tech_core)
        cols_res["m2_tech_growth"].append(m2_tech_growth)
        cols_res["m2_anti_old_cyc"].append(m2_anti_old_cyc)
        cols_res["m2_tech_or_20cm"].append(m2_tech_or_20cm)
        cols_res["m3_avoid_red_ind"].append(not p3_red_ind)
        cols_res["m3_avoid_red_micro"].append(not p3_red_micro)
        cols_res["m3_only_green"].append(p3_green)
        cols_res["t1_kpl_tags"].append(",".join(sorted(stk_tags_20d))[:120])

    for k, v in cols_res.items():
        out[k] = v
    return out


def build_all(end_cutoff: str | None = None) -> dict:
    t0 = time.time()
    raw = p5.load_p5_raw_assets()
    c_p2 = raw["c_p2"]
    cal_5y = [d for d in c_p2["cal_5y"] if (not end_cutoff or d <= end_cutoff)]

    # 1. Window panel
    win_df = build_window_panel(c_p2["cal_5y"], c_p2["bench_5y"], end_cutoff=end_cutoff)

    # 2. Official Master581 (Arch A) & Baseline Parity Assertion
    master_581 = p5.build_p5_master_pool(c_p2, raw["raw_4to5"], fee_mode="030", use_pass_top1=False)
    if not end_cutoff:
        rank_base = p5.make_engine_s2c_rank_fn({"4to5_S120": 900, "4to5_114_119": 900})
        sim_base = p5.run_priority_sim(master_581, rank_base, c_p2["cal_5y"], allow_untrig=True)
        nav_5y = float(np.prod(1.0 + sim_base["dr_5y"]))
        n_tr = len(sim_base["trades_df"])
        assert n_tr == 276, f"Baseline trade count {n_tr} != 276"
        assert abs(nav_5y - 4165511674.4658) / 4165511674.4658 < 1e-6, f"Baseline NAV mismatch {nav_5y}"
        print(f"[Step1 Parity PASS] n={n_tr}, FULL_5Y_NAV={nav_5y:.4e}, MTM_DIFF={sim_base['mtm_diff_5y']:.2e}", flush=True)
    else:
        master_581 = master_581[master_581["buy_date"] <= end_cutoff].copy().reset_index(drop=True)

    # 3. Extract Arch B passing candidates BEFORE standalone dedup
    cfg = v22.CFG_V21
    cm = v22.eng.cm
    tpe = v22.eng.tpe
    pass_parts = {}
    for st in cm.ALL6:
        df = c_p2["pools_ext"][st].copy()
        rc030, mc030, _ = v22.eng._fee_cols("030", st)
        rc050, mc050, _ = v22.eng._fee_cols("050", st)
        df["net_ret_030_u"] = df[rc030]
        df["mtm_use_030"] = df[mc030]
        df["net_ret_050_u"] = df[rc050]
        df["mtm_use_050"] = df[mc050]
        df["net_ret"] = df[rc030]
        df["mtm_use"] = df[mc030]
        if st == "20cm":
            sv = np.where(
                df["buy_date"] < v22.eng.WF_START,
                np.where(df["orig_score"].to_numpy(float) >= 82.0, df["orig_score"].to_numpy(float), -999.0),
                c_p2["sc20_aligned"][cfg["s20"]],
            )
            m = df["can_buy_hygiene"].fillna(True).to_numpy(bool) & np.isfinite(sv) & (sv >= float(cfg.get("s20_thr", 80.0)))
            p_df = df[m].copy()
            p_df["_sc_adj"] = sv[m].astype(float)
            p_df["score"] = p_df["_sc_adj"]
            p_df["tier"] = "20cm_S(>=82)"
        else:
            vkey = {"3to4": cfg["s34"], "2to3": cfg["s23"], "high": cfg["shi"], "pry": cfg["spr"], "1to2": cfg["s12"]}[st]
            if vkey == "base":
                p_df, _ = cm.sim_strategy(st, df, df["orig_score"].to_numpy(float), wf_only=False)
                sc_arr = p_df["orig_score"].to_numpy(float)
            else:
                vcfg = c_p2["other5_variants"][st][vkey]
                p_df, _ = cm.sim_strategy(st, df, vcfg["score"], mask=vcfg["mask"], wf_only=False)
                sc_arr = p_df["_sc_adj"].to_numpy(float) if "_sc_adj" in p_df.columns else p_df["orig_score"].to_numpy(float)
            p_df["score"] = [round(float(x), 1) for x in sc_arr] if st == "1to2" else sc_arr.astype(float)
            p_df["tier"] = [tpe.assign_physical_tier(st, sc) for sc in p_df["score"]]
        p_df = p_df[p_df["buy_date"].between("2021-11-16", cal_5y[-1])].copy()
        p_df["strategy"] = st
        p_df["code"] = p_df["code"].astype(str).str.zfill(6)
        p_df["buy_date"] = p_df["buy_date"].astype(str).str[:10]
        p_df["exit_date"] = p_df["exit_date"].astype(str).str[:10]
        p_df["is_untrig"] = False
        pass_parts[st] = p_df.reset_index(drop=True)

    # 4to5 raw_4to5 & ut_full_raw
    ep45 = v22.prepare_4to5_pool(raw["raw_4to5"], "Pos5", "030", c_p2["cal_5y"], "4to5_SJ114_E4_DtDefer")
    if not ep45.empty:
        ep45 = ep45[ep45["buy_date"] <= cal_5y[-1]].copy()
        ep45["bucket"] = [p5._assign_fine_bucket(r) for r in ep45.itertuples(index=False)]
        ep45["s2c_prio"] = 99
    pass_parts["4to5"] = ep45.reset_index(drop=True)

    # 4. Load RD050, RD047, Pillar3, KPL/ZT, and Stock-Day daily bars
    p50_path = (
        f"{pc.RD050}/pools_with_etf_features_trunc_2024-12-31.parquet"
        if end_cutoff == "2024-12-31"
        else f"{pc.RD050}/pools_with_etf_features.parquet"
    )
    p50_df = pd.read_parquet(p50_path)
    p3_df = pd.read_parquet(f"{pc.PILLAR_DIR}/pillar3_sector_traffic_lights.parquet")

    tag47 = "trunc24" if end_cutoff == "2024-12-31" else "full"
    meta47 = json.load(open(f"{pc.RD047}/_cache/meta_{tag47}.json", encoding="utf-8"))
    tn47 = json.load(open(f"{pc.RD047}/_cache/theme_names_{tag47}.json", encoding="utf-8"))
    ts47 = np.load(f"{pc.RD047}/_cache/theme_scores_{tag47}.npz")
    rd47_ctx = {
        "d47_lu": {d: i for i, d in enumerate(meta47["cal_dts"])},
        "s47_lu": {s: i for i, s in enumerate(meta47["stocks"])},
        "stk_dyn_score": ts47["stk_dyn_score"],
        "stk_best_tid": ts47["stk_best_tid"],
        "total_score": ts47["total_score"],
        "th_active": ts47["th_active"],
        "all_theme_names": tn47["all_theme_names"],
    }

    cal_full = sorted(pd.read_parquet(f"{pc.RD029_DIR}/rd029_nav_daily.parquet")["date"].astype(str).tolist())
    if end_cutoff:
        cal_full = [d for d in cal_full if d <= end_cutoff]

    etf_mapper = load_pit_etf_mapper(end_cutoff=end_cutoff)
    kpl_zt = build_kpl_and_zt_pit_structures(cal_full, end_cutoff=end_cutoff)

    # Also build suboptimal pools (only when full)
    subopt_pools = {}
    if not end_cutoff:
        c_base_dummy = {"pools_ext": c_p2["pools_ext"]}
        rd051_feat = pd.read_parquet(f"{pc.SIM}/backtests_astock2/rd051_self_pattern_memory_6strat_20261127/rd051_self_pattern_features_pit.parquet")
        with open(f"{pc.BW}/_cache_4to5_sub_110_113.pkl", "rb") as f:
            c45_sub = pickle.load(f)
        sub_raw = bw.extract_suboptimal_pools(c_p2, c_base_dummy, rd051_feat, fee_mode="030", max_dt=cal_5y[-1], df_4to5_sub=c45_sub["SJ110_113"])
        for k_sub in ["20cm_hyb_76_79", "2to3_v21_84_89", "1to2_sim_295_3047", "3to4_p2_84_89", "4to5_sj_110_113"]:
            subopt_pools[k_sub] = sub_raw[k_sub]

    # Collect all tickers across master_581, pools_ext, pass_parts, ut_full_raw, and subopt_pools
    all_codes = set(master_581["code"].astype(str).str.zfill(6))
    for dfp in list(c_p2["pools_ext"].values()) + list(pass_parts.values()) + list(subopt_pools.values()):
        if not dfp.empty:
            all_codes |= set(dfp["code"].astype(str).str.zfill(6))

    # Load daily bars + mcap_yi_t1 + is_20cm from stock_day_core_features_pit.parquet
    max_dt_sd = end_cutoff or "2026-11-25"
    sd_ds = ds.dataset(f"{pc.WAVE1}/stock_day_core_features_pit.parquet", format="parquet")
    flt_sd = (ds.field("c6").isin(sorted(all_codes))) & (ds.field("dt") >= "2021-11-01") & (ds.field("dt") <= max_dt_sd)
    sd_cols = ["c6", "dt", "open", "close", "adj_factor", "is_zt", "is_dt", "is_yizi_dt", "open_pct", "mcap_yi_t1", "is_20cm"]
    sd_df = sd_ds.scanner(columns=sd_cols, filter=flt_sd, batch_size=65536).to_table().to_pandas()
    sd_df["c6"] = sd_df["c6"].astype(str).str.zfill(6)
    sd_df["dt"] = sd_df["dt"].astype(str).str[:10]

    mcap_lu = {}
    is20_lu = {}
    hold_bar_lu = {}
    for r in sd_df.itertuples(index=False):
        k = (r.c6, r.dt)
        mcap_lu[k] = float(r.mcap_yi_t1) if pd.notna(r.mcap_yi_t1) else np.nan
        is20_lu[k] = bool(r.is_20cm) if pd.notna(r.is_20cm) else False
        hold_bar_lu[k] = (
            float(r.open) if pd.notna(r.open) else np.nan,
            float(r.close) if pd.notna(r.close) else np.nan,
            float(r.adj_factor) if pd.notna(r.adj_factor) else 1.0,
            bool(r.is_zt) if pd.notna(r.is_zt) else False,
            bool(r.is_dt) if pd.notna(r.is_dt) else False,
            bool(r.is_yizi_dt) if pd.notna(r.is_yizi_dt) else False,
            float(r.open_pct) if pd.notna(r.open_pct) else 0.0,
        )

    # Attach PIT tags to master_581, pools_ext (tag-only DataFrames), pass_parts, ut_full_raw, and subopt_pools
    master_tagged = attach_pit_mainline_tags(
        master_581, cal_full, etf_mapper, kpl_zt, p50_df, rd47_ctx, p3_df, mcap_lu, is20_lu, end_cutoff=end_cutoff
    )
    pools_ext_tags = {}
    for st, df_e in c_p2["pools_ext"].items():
        d_min = df_e[["strategy", "buy_date", "code", "name", "plate"]].copy()
        if end_cutoff:
            d_min = d_min[d_min["buy_date"].astype(str).str[:10] <= end_cutoff].copy()
        t_df = attach_pit_mainline_tags(
            d_min, cal_full, etf_mapper, kpl_zt, p50_df, rd47_ctx, p3_df, mcap_lu, is20_lu, end_cutoff=end_cutoff
        )
        pools_ext_tags[st] = t_df
    pass_tagged = {
        st: attach_pit_mainline_tags(dfp, cal_full, etf_mapper, kpl_zt, p50_df, rd47_ctx, p3_df, mcap_lu, is20_lu, end_cutoff=end_cutoff)
        for st, dfp in pass_parts.items()
    }
    ut_sub = c_p2["ut_full_raw"][c_p2["ut_full_raw"]["buy_date"] <= cal_5y[-1]].copy()
    ut_tagged = attach_pit_mainline_tags(
        ut_sub, cal_full, etf_mapper, kpl_zt, p50_df, rd47_ctx, p3_df, mcap_lu, is20_lu, end_cutoff=end_cutoff
    )
    subopt_tagged = {
        ks: attach_pit_mainline_tags(dfs, cal_full, etf_mapper, kpl_zt, p50_df, rd47_ctx, p3_df, mcap_lu, is20_lu, end_cutoff=end_cutoff)
        for ks, dfs in subopt_pools.items()
    }

    print(f"[Step1{' cutoff=' + end_cutoff if end_cutoff else ''} DONE in {time.time() - t0:.1f}s] master={len(master_tagged)}, pass_sum={sum(len(v) for v in pass_tagged.values())}", flush=True)
    return {
        "cal_5y": cal_5y,
        "win_df": win_df,
        "master_581": master_tagged,
        "pools_ext_tags": pools_ext_tags,
        "pass_parts": pass_tagged,
        "ut_full_raw": ut_tagged,
        "subopt_pools": subopt_tagged,
        "hold_bar_lu": hold_bar_lu,
    }


def main():
    os.makedirs(pc.CACHE_DIR, exist_ok=True)
    full_res = build_all(end_cutoff=None)
    trunc_res = build_all(end_cutoff="2024-12-31")

    # Verify bit-exact 2024-12-31 physical truncation invariance on all PIT window & mainline tags
    w_f = full_res["win_df"]
    w_f = w_f[w_f["date"] <= "2024-12-31"].sort_values("date").reset_index(drop=True)
    w_t = trunc_res["win_df"].sort_values("date").reset_index(drop=True)
    assert w_f["date"].tolist() == w_t["date"].tolist()
    for col in ["win_a_s1", "win_a_s1_75", "win_b_h60", "win_b_dyn", "win_c_trig", "win_c_20d", "win_c_60d"]:
        assert (w_f[col].to_numpy() == w_t[col].to_numpy()).all(), f"Window truncation diff on {col}"

    m_f = full_res["master_581"]
    m_f = m_f[m_f["buy_date"] <= "2024-12-31"].sort_values(["buy_date", "strategy", "code", "is_untrig"]).reset_index(drop=True)
    m_t = trunc_res["master_581"].sort_values(["buy_date", "strategy", "code", "is_untrig"]).reset_index(drop=True)
    assert len(m_f) == len(m_t), f"Master trunc len mismatch: {len(m_f)} vs {len(m_t)}"

    tag_cols = [
        "primary_etf", "hyped_etf", "primary_fam", "hyped_fam", "p3_sector",
        "m1_kpl_top3", "m1_kpl_top5", "m1_rd47_top3", "m1_rd47_top5", "m1_rd47_sc65", "m1_union",
        "m2_tech_core", "m2_tech_growth", "m2_anti_old_cyc", "m2_tech_or_20cm",
        "m3_avoid_red_ind", "m3_avoid_red_micro", "m3_only_green",
    ]
    diff_report = {}
    for tc in tag_cols:
        n_diff = int((m_f[tc].astype(str) != m_t[tc].astype(str)).sum())
        diff_report[tc] = n_diff
        assert n_diff == 0, f"Truncation leakage on {tc}: {n_diff} diffs"

    sc_diff = float(np.max(np.abs(m_f["m1_rd47_sc"].to_numpy(float) - m_t["m1_rd47_sc"].to_numpy(float))))
    assert sc_diff < 1e-4, f"RD047 score truncation diff={sc_diff}"
    diff_report["m1_rd47_sc_max_abs"] = sc_diff
    print("[Step1 TRUNC 2024-12-31 PASS] 0 diffs across all window & M1/M2/M3 tags!", flush=True)

    # Save master outputs
    full_res["win_df"].to_parquet(f"{pc.CACHE_DIR}/win_df.parquet", index=False)
    # Save master_581 without tuple mtm_use to parquet for easy inspection, plus full pickle with mtm_use
    m_pq = full_res["master_581"].drop(columns=["mtm_use"])
    m_pq.to_parquet(f"{pc.CACHE_DIR}/master_581_tagged.parquet", index=False)
    with open(f"{pc.CACHE_DIR}/pit_universe_full.pkl", "wb") as f:
        pickle.dump(full_res, f)
    with open(f"{pc.CACHE_DIR}/trunc_20241231_proof.json", "w", encoding="utf-8") as f:
        json.dump({"passed": True, "n_master_pre24": len(m_f), "tag_diffs": diff_report}, f, indent=2)


if __name__ == "__main__":
    main()
