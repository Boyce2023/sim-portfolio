#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p2_d3_reports.py
Domain 3 (`B3_BrokerIce_IndRep95_Rev`, 102 factors):
  - 3A (22, 2021+): Stock cold-start 180d silence icebreak, 2..5 org cluster, 2nd-org trigger, Tier-1 vs tail orgs
  - 3B (20, 2021+): Broker lead vs Guba (strictly pub_time<=15:00 & ranked in guba_180d>0) & Xueqiu & read/post surge
  - 3C (25: 15 2021+ title/Class-A/B/downgrade + 10 2024+ same-FY qfq-guarded EPS revisions, NO y1/y0 division!)
  - 3D (35, 2021+): Stock & Industry 250d/500d P95 blowoff escape + de-drifted TMT/NonTMT/SubTheme industry reports
Exclude 头豹研究院; 00:00:00 reports shifted strictly to T+1; ZERO sell-side target prices or Buy ratings (D8).
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import gc
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa

from s2_w2b_common import (
    DATA_DIR,
    IND_TO_SW2_ALIASES,
    SUBTHEME_KW_PATTERNS,
    TOP_INST_BROKERS,
    DiskArrayStore,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    load_raw_slice,
    map_pub_dt_to_idx,
    map_report_dt_to_idx,
    rolling_max,
    rolling_mean,
    rolling_median,
    rolling_rank_pct,
    rolling_std,
    rolling_sum,
    sqlite_ro,
    within_sw_rank_pct,
)

CLASS_A_SW2 = frozenset({"电池", "休闲食品", "电网设备", "软件开发", "银行Ⅱ", "国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ"})
CLASS_B_SW2 = frozenset({"光伏设备", "半导体", "消费电子", "汽车零部件", "IT服务Ⅱ", "电力"})
TMT_WHITE_SW2 = frozenset({"软件开发", "数字媒体", "消费电子", "游戏Ⅱ", "通信设备", "航天装备Ⅱ"})
ADVMFG_CYC_VETO_SW2 = frozenset({"乘用车", "电池", "普钢", "能源金属", "化学原料", "医疗美容", "一般零售", "白酒Ⅱ"})
BULGE_ORGS = frozenset({"中信证券", "中金公司", "华泰证券", "国泰君安", "广发证券"})
BOUTIQUE_ORGS = frozenset({"东吴证券", "民生证券", "开源证券", "国金证券"})
TIER1_COLD_ORGS = frozenset({"国信证券", "国金证券", "民生证券"})
TAIL_COLD_ORGS = frozenset({"华鑫证券", "太平洋", "太平洋证券"})

EPS24_FACTORS = frozenset({
    "b3_eps_same_broker_rev60", "b3_eps_same_broker_up_rat60", "b3_eps_med_rev_30v180",
    "b3_eps_med_rev_60v180", "b3_eps_y1_rev_60v180", "b3_eps_dispersion_neg",
    "b3_eps_classA_up_confirm", "b3_anti_classB_eps_chase", "b3_anti_ret60_beat_exhaust",
    "b3_eps_rev_x_dd60",
})


def _exact_unique_org_single(ei_arr: np.ndarray, cj_arr: np.ndarray, org_arr: np.ndarray, T_len: int, N: int, w: int) -> np.ndarray:
    if len(ei_arr) == 0:
        return np.zeros((T_len, N), dtype=np.float32)
    df_u = pd.DataFrame({"cj": cj_arr, "org": org_arr, "ei": ei_arr}).drop_duplicates().sort_values(["cj", "org", "ei"])
    c_u = df_u["cj"].to_numpy(np.int32)
    o_u = df_u["org"].to_numpy(np.int32)
    e_u = df_u["ei"].to_numpy(np.int32)
    del df_u
    n_rows = len(e_u)
    same_pair = np.zeros(n_rows, dtype=bool)
    same_pair[1:] = (c_u[1:] == c_u[:-1]) & (o_u[1:] == o_u[:-1])
    next_ei = np.full(n_rows, T_len + 1000, dtype=np.int32)
    if n_rows > 1:
        next_ei[:-1] = np.where(same_pair[1:], e_u[1:], T_len + 1000)

    diff = np.zeros((T_len + 1, N), dtype=np.int16)
    np.add.at(diff, (e_u, c_u), 1)
    end_i = np.minimum(next_ei, e_u + w)
    m_end = end_i < T_len
    if m_end.any():
        np.add.at(diff, (end_i[m_end], c_u[m_end]), -1)
    out = np.cumsum(diff[:T_len], axis=0, dtype=np.int32).astype(np.float32)
    del diff
    return out


def _scan_guba_xueqiu_21(ctx: dict, idx_21_req: np.ndarray, listed_21: np.ndarray, trad_21: np.ndarray) -> dict[str, np.ndarray]:
    """
    Strictly PIT scan of `xueqiu_posts` (`created_time_str`) and `guba_posts` (`pub_time`),
    NEVER `d1_date`, ranking Guba cross-sectionally strictly within `guba_180d > 0`.
    """
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    pad_s0 = max(0, i21_ev - 200)
    off21 = i21_ev - pad_s0
    T_pad = T_ev - pad_s0
    d_min = str(dates_ev[pad_s0])

    xq_cnt = np.zeros((T_pad, N), dtype=np.float32)
    gb_cnt = np.zeros((T_pad, N), dtype=np.float32)
    gb_read = np.zeros((T_pad, N), dtype=np.float32)

    conn = sqlite_ro(DATA_DIR / "xueqiu_guba_5y_pit.db")
    conn.execute("PRAGMA cache_size = -16384")
    cur_x = conn.execute(
        "SELECT symbol, created_time_str FROM xueqiu_posts "
        "WHERE substr(created_time_str,1,10) >= ? AND substr(created_time_str,1,10) <= ?",
        (d_min, cutoff),
    )
    xb = cur_x.fetchmany(15000)
    while xb:
        eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in xb], dtype=object), dates_ev, "15:00:00") - pad_s0
        c_arr = np.array([c6_j.get(str(r[0] or "").strip().zfill(6), -1) for r in xb], dtype=np.int32)
        ok = (eod >= 0) & (eod < T_pad) & (c_arr >= 0)
        if ok.any():
            np.add.at(xq_cnt, (eod[ok], c_arr[ok]), 1.0)
        xb = cur_x.fetchmany(15000)

    cur_g = conn.execute(
        "SELECT sec_code, pub_time, read_cnt FROM guba_posts "
        "WHERE substr(pub_time,1,10) >= ? AND substr(pub_time,1,10) <= ?",
        (d_min, cutoff),
    )
    gb = cur_g.fetchmany(40000)
    while gb:
        eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in gb], dtype=object), dates_ev, "15:00:00") - pad_s0
        c_arr = np.array([c6_j.get(str(r[0] or "").strip().zfill(6), -1) for r in gb], dtype=np.int32)
        rd_arr = np.array([max(0.0, float(r[2] or 0.0)) for r in gb], dtype=np.float32)
        ok = (eod >= 0) & (eod < T_pad) & (c_arr >= 0)
        if ok.any():
            np.add.at(gb_cnt, (eod[ok], c_arr[ok]), 1.0)
            np.add.at(gb_read, (eod[ok], c_arr[ok]), rd_arr[ok])
        gb = cur_g.fetchmany(40000)
    conn.close()

    gb_180 = rolling_sum(gb_cnt, 180, min_p=1)[off21 + idx_21_req].copy()
    gb_5 = rolling_sum(gb_cnt, 5, min_p=1)[off21 + idx_21_req].copy()
    gb_20 = rolling_sum(gb_cnt, 20, min_p=1)[off21 + idx_21_req].copy()
    rd_5 = rolling_sum(gb_read, 5, min_p=1)[off21 + idx_21_req].copy()
    rd_60p = lag_mat(rolling_sum(gb_read, 60, min_p=1), 5)[off21 + idx_21_req].copy()
    cnt_60p = lag_mat(rolling_sum(gb_cnt, 60, min_p=1), 5)[off21 + idx_21_req].copy()
    del gb_cnt, gb_read

    xq_20 = rolling_sum(xq_cnt, 20, min_p=1)[off21 + idx_21_req].copy()
    del xq_cnt
    gc.collect()

    # Causal active coverage gates so crawl gaps stay NaN instead of zero-spiking
    n_act_gb = np.sum(listed_21 & (gb_180 > 0.0), axis=1, keepdims=True)
    tot_gb20 = np.sum(np.where(listed_21, gb_20, 0.0), axis=1, keepdims=True)
    gb_mask = trad_21 & (gb_180 > 0.0) & (n_act_gb >= 100) & (tot_gb20 >= 50.0)
    gb_20_pct = cs_rank_pct(gb_20, gb_mask, min_n=20)
    gb_5_pct = cs_rank_pct(gb_5, gb_mask, min_n=20)

    n_act_xq = np.sum(listed_21 & (xq_20 > 0.0), axis=1, keepdims=True)
    tot_xq20 = np.sum(np.where(listed_21, xq_20, 0.0), axis=1, keepdims=True)
    xq_mask = trad_21 & (n_act_xq >= 60) & (tot_xq20 >= 30.0)
    xq_20_pct = cs_rank_pct(xq_20, xq_mask, min_n=20)

    with np.errstate(divide="ignore", invalid="ignore"):
        rpp_5 = np.where(gb_5 >= 1.0, rd_5 / np.maximum(gb_5, 1.0), np.nan)
        rpp_60 = np.where(cnt_60p >= 3.0, rd_60p / np.maximum(cnt_60p, 1.0), np.nan)
        rpp_surge = np.where(gb_mask & np.isfinite(rpp_5) & np.isfinite(rpp_60) & (rpp_60 > 0), np.clip(rpp_5 / np.maximum(rpp_60, 1.0), 0.1, 15.0), np.nan).astype(np.float32)

    del gb_5, gb_20, rd_5, rd_60p, cnt_60p, gb_180, n_act_gb, tot_gb20, n_act_xq, tot_xq20, gb_mask, xq_mask
    gc.collect()
    return {
        "gb_20_pct": gb_20_pct,
        "gb_5_pct": gb_5_pct,
        "xq_20": np.where(np.isfinite(xq_20_pct), xq_20, np.nan).astype(np.float32),
        "xq_20_pct": xq_20_pct,
        "rpp_surge": rpp_surge,
    }


def _build_industry_reports_21(ctx: dict, idx_21_req: np.ndarray, sw1_21: np.ndarray, sw2_21: np.ndarray, vocab: dict, sw2_r60_21: np.ndarray, trad_21: np.ndarray) -> dict[str, np.ndarray]:
    """Load `a_industry_reports_5y_pit.parquet` (excl 头豹研究院, 00:00:00->T+1) -> SW2, SW1, SubTheme."""
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    i21_ev, T_ev = ctx["i21_ev"], ctx["T_ev"]
    T_21 = T_ev - i21_ev
    M21 = len(idx_21_req)

    sw1_names, sw2_names = vocab["sw1"], vocab["sw2"]
    sw1_to_id = {nm: idx for idx, nm in enumerate(sw1_names)}
    sw2_to_id = {nm: idx for idx, nm in enumerate(sw2_names)}
    K1, K2 = len(sw1_names) + 1, len(sw2_names) + 1

    ind = pd.read_parquet(
        DATA_DIR / "a_industry_reports_5y_pit.parquet",
        columns=["publish_date", "publish_datetime", "title", "org_name", "org_code", "is_first_coverage", "industry_name"],
    )
    pa.default_memory_pool().release_unused()
    ind["pdate"] = ind["publish_date"].astype(str).str.slice(0, 10)
    ind = ind[(ind["pdate"] <= cutoff) & (ind["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
    ind["ei21"] = map_report_dt_to_idx(ind["pdate"].to_numpy(object), ind["publish_datetime"].to_numpy(object), dates_ev) - i21_ev
    ind = ind[(ind["ei21"] >= 0) & (ind["ei21"] < T_21)].reset_index(drop=True)

    sw2_cnt = np.zeros((T_21, K2), dtype=np.float32)
    sw2_fc = np.zeros((T_21, K2), dtype=np.float32)
    sw2_tier1 = np.zeros((T_21, K2), dtype=np.float32)
    sw2_ai = np.zeros((T_21, K2), dtype=np.float32)
    sw2_ov = np.zeros((T_21, K2), dtype=np.float32)
    sw2_dp = np.zeros((T_21, K2), dtype=np.float32)
    sw2_ord = np.zeros((T_21, K2), dtype=np.float32)
    sw2_pol = np.zeros((T_21, K2), dtype=np.float32)
    sw1_cnt = np.zeros((T_21, K1), dtype=np.float32)

    sub_ids = [p[0] for p in SUBTHEME_KW_PATTERNS]
    sub_to_id = {s: i for i, s in enumerate(sub_ids)}
    sub_rx = [(i, re.compile(pat)) for i, (_, pat) in enumerate(SUBTHEME_KW_PATTERNS)]
    Ks = len(sub_ids) + 1
    sub_cnt = np.zeros((T_21, Ks), dtype=np.float32)

    # SW2 -> SW1 parent map
    sw2_parent_sw1 = {s: "" for s in sw2_names}
    for t_i in range(M21):
        pass
    # Build static SW2->SW1 from observed sw1_21/sw2_21
    for t_i in range(0, M21, max(1, M21 // 15)):
        v = (sw2_21[t_i] >= 0) & (sw2_21[t_i] < len(sw2_names)) & (sw1_21[t_i] >= 0) & (sw1_21[t_i] < len(sw1_names))
        if v.any():
            for w2, w1 in zip(sw2_21[t_i, v], sw1_21[t_i, v]):
                if not sw2_parent_sw1[sw2_names[int(w2)]]:
                    sw2_parent_sw1[sw2_names[int(w2)]] = sw1_names[int(w1)]

    rx_ai = re.compile(r"(AI|算力|大模型|光模块|机器人|半导体|国产替代)")
    rx_ov = re.compile(r"(出海|海外|出口|全球化)")
    rx_dp = re.compile(r"(深度|专题|框架|复盘|白皮书)")
    rx_ord = re.compile(r"(订单|排产|扩产|招标|量产|放量)")
    rx_pol = re.compile(r"(政策|以旧换新|国企改革|并购|重组|化债|财政)")

    eis = ind["ei21"].to_numpy(np.int32)
    inames = ind["industry_name"].fillna("").astype(str).str.strip().tolist()
    titles = ind["title"].fillna("").astype(str).tolist()
    fcs = ind["is_first_coverage"].fillna(False).to_numpy(bool)
    tops = np.array([str(x or "").strip() in TOP_INST_BROKERS for x in ind["org_name"]], dtype=bool)
    org_s = np.where(ind["org_code"].fillna("").astype(str).str.strip() != "", ind["org_code"].fillna("").astype(str).str.strip(), ind["org_name"].fillna("").astype(str).str.strip())
    _, org_ids = np.unique(org_s, return_inverse=True)

    sw2_org_rows: list[tuple[int, int, int]] = []
    for i, nm in enumerate(inames):
        ei = int(eis[i])
        ti = titles[i]
        h_ai = 1.0 if rx_ai.search(ti) else 0.0
        h_ov = 1.0 if rx_ov.search(ti) else 0.0
        h_dp = 1.0 if rx_dp.search(ti) else 0.0
        h_or = 1.0 if rx_ord.search(ti) else 0.0
        h_po = 1.0 if rx_pol.search(ti) else 0.0

        # SubTheme hits
        txt = f"{ti} {nm}"
        for sidx, srx in sub_rx:
            if srx.search(txt):
                sub_cnt[ei, sidx] += 1.0
                break

        if nm in sw2_to_id:
            targets = [(sw2_to_id[nm], 1.0)]
        elif nm in IND_TO_SW2_ALIASES:
            als = [sw2_to_id[a] for a in IND_TO_SW2_ALIASES[nm] if a in sw2_to_id]
            if not als:
                continue
            w = 1.0 / float(len(als))
            targets = [(k, w) for k in als]
        else:
            targets = []

        if nm in ("银行", "银行Ⅱ") and "银行" in sw1_to_id:
            sw1_cnt[ei, sw1_to_id["银行"]] += 1.0
        elif nm in sw1_to_id:
            sw1_cnt[ei, sw1_to_id[nm]] += 1.0
        elif targets:
            for k, w in targets:
                p1 = sw2_parent_sw1.get(sw2_names[k], "")
                if p1 in sw1_to_id:
                    sw1_cnt[ei, sw1_to_id[p1]] += w

        for k, w in targets:
            sw2_cnt[ei, k] += w
            if fcs[i]: sw2_fc[ei, k] += w
            if tops[i]: sw2_tier1[ei, k] += w
            if h_ai: sw2_ai[ei, k] += w
            if h_ov: sw2_ov[ei, k] += w
            if h_dp: sw2_dp[ei, k] += w
            if h_or: sw2_ord[ei, k] += w
            if h_po: sw2_pol[ei, k] += w
            if w >= 0.99:
                sw2_org_rows.append((ei, k, int(org_ids[i])))

    # Org breadth & HHI over trailing 20d per SW2 (fast event histogram)
    sw2_uorg20 = np.zeros((T_21, K2), dtype=np.float32)
    sw2_org_hhi20 = np.full((T_21, K2), np.nan, dtype=np.float32)
    if sw2_org_rows:
        df_o = pd.DataFrame(sw2_org_rows, columns=["ei", "ki", "org"]).sort_values(["ki", "ei", "org"])
        # Build sliding count per (ki, ei)
        for ki_v, grp in df_o.groupby("ki", sort=False):
            es = grp["ei"].to_numpy(np.int32)
            os_v = grp["org"].to_numpy(np.int32)
            brk = np.flatnonzero(es[1:] != es[:-1]) + 1
            day_starts = np.concatenate(([0], brk))
            day_ends = np.concatenate((brk, [len(es)]))
            day_e = es[day_starts]
            day_map = {int(day_e[di]): (int(day_starts[di]), int(day_ends[di])) for di in range(len(day_e))}
            win_counts: dict[int, int] = {}
            for t in range(T_21):
                if t in day_map:
                    s_i, e_i = day_map[t]
                    for o in os_v[s_i:e_i]:
                        oi = int(o)
                        win_counts[oi] = win_counts.get(oi, 0) + 1
                old_t = t - 20
                if old_t in day_map:
                    s_i, e_i = day_map[old_t]
                    for o in os_v[s_i:e_i]:
                        oi = int(o)
                        nv = win_counts.get(oi, 0) - 1
                        if nv <= 0:
                            win_counts.pop(oi, None)
                        else:
                            win_counts[oi] = nv
                if win_counts:
                    sw2_uorg20[t, ki_v] = float(len(win_counts))
                    tot_o = float(sum(win_counts.values()))
                    sw2_org_hhi20[t, ki_v] = float(sum((c / tot_o) ** 2 for c in win_counts.values()))
        del df_o
    del ind, sw2_org_rows

    def _shares(mat: np.ndarray, n_cols: int, wins: tuple[int, ...]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        tot_d = np.sum(mat[:, :n_cols], axis=1, keepdims=True)
        cs_d, sh_d = {}, {}
        for w in wins:
            rs = pd.DataFrame(mat[:, :n_cols]).rolling(w, min_periods=1).sum().to_numpy(np.float32)
            rt = pd.DataFrame(tot_d).rolling(w, min_periods=1).sum().to_numpy(np.float32)
            sh = np.where(rt >= 5.0, rs / np.maximum(rt, 1.0), np.nan).astype(np.float32)
            rs_f = np.full(mat.shape, np.nan, dtype=np.float32); rs_f[:, :n_cols] = rs
            sh_f = np.full(mat.shape, np.nan, dtype=np.float32); sh_f[:, :n_cols] = sh
            cs_d[w], sh_d[w] = rs_f, sh_f
        return cs_d, sh_d

    c2, sh2 = _shares(sw2_cnt, len(sw2_names), (5, 20, 30, 60, 120))
    mu_120 = lag_mat(pd.DataFrame(sh2[20]).rolling(120, min_periods=20).mean().to_numpy(np.float32), 20)
    sd_120 = np.maximum(lag_mat(pd.DataFrame(sh2[20]).rolling(120, min_periods=20).std().to_numpy(np.float32), 20), 0.0015)
    z_20v120 = ((sh2[20] - mu_120) / sd_120).astype(np.float32)

    mu_60 = lag_mat(pd.DataFrame(sh2[5]).rolling(60, min_periods=15).mean().to_numpy(np.float32), 5)
    sd_60 = np.maximum(lag_mat(pd.DataFrame(sh2[5]).rolling(60, min_periods=15).std().to_numpy(np.float32), 5), 0.0020)
    z_5v60 = ((sh2[5] - mu_60) / sd_60).astype(np.float32)
    rat_20v120 = (sh2[20] / np.maximum(sh2[120], 0.002)).astype(np.float32)
    diff_20m120 = (sh2[20] - sh2[120]).astype(np.float32)

    sh30_pct250 = np.full((T_21, K2), np.nan, dtype=np.float32)
    sh30_pct500 = np.full((T_21, K2), np.nan, dtype=np.float32)
    sh30_pct250[:, :len(sw2_names)] = pd.DataFrame(sh2[30][:, :len(sw2_names)]).rolling(250, min_periods=40).rank(pct=True).to_numpy(np.float32)
    sh30_pct500[:, :len(sw2_names)] = pd.DataFrame(sh2[30][:, :len(sw2_names)]).rolling(500, min_periods=60).rank(pct=True).to_numpy(np.float32)

    # Ratios within SW2 reports
    def _rat20_120(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r20 = pd.DataFrame(m[:, :len(sw2_names)]).rolling(20, min_periods=1).sum().to_numpy(np.float32)
        r120 = pd.DataFrame(m[:, :len(sw2_names)]).rolling(120, min_periods=1).sum().to_numpy(np.float32)
        f20 = np.full((T_21, K2), np.nan, dtype=np.float32); f20[:, :len(sw2_names)] = r20 / np.maximum(c2[20][:, :len(sw2_names)], 1.0)
        fd = np.full((T_21, K2), np.nan, dtype=np.float32); fd[:, :len(sw2_names)] = (r20 / np.maximum(c2[20][:, :len(sw2_names)], 1.0)) - (r120 / np.maximum(c2[120][:, :len(sw2_names)], 1.0))
        return f20, fd

    fc_rat20, _ = _rat20_120(sw2_fc)
    t1_rat20, _ = _rat20_120(sw2_tier1)
    _, ai_surge = _rat20_120(sw2_ai)
    _, ov_surge = _rat20_120(sw2_ov)
    _, dp_surge = _rat20_120(sw2_dp)
    _, ord_surge = _rat20_120(sw2_ord)
    _, pol_surge = _rat20_120(sw2_pol)
    del sw2_fc, sw2_tier1, sw2_ai, sw2_ov, sw2_dp, sw2_ord, sw2_pol, sw2_cnt

    # SW1 Z20v120
    _, s1_sh = _shares(sw1_cnt, len(sw1_names), (20,))
    s1_mu = lag_mat(pd.DataFrame(s1_sh[20]).rolling(120, min_periods=20).mean().to_numpy(np.float32), 20)
    s1_sd = np.maximum(lag_mat(pd.DataFrame(s1_sh[20]).rolling(120, min_periods=20).std().to_numpy(np.float32), 20), 0.002)
    sw1_z = ((s1_sh[20] - s1_mu) / s1_sd).astype(np.float32)
    del sw1_cnt, s1_sh, s1_mu, s1_sd

    # SubTheme Z20v120 mapped back via SW2->SUB_THEME primary (static map from SW2_TO_SUBTHEMES)
    from s2_w2b_common import SW2_TO_SUBTHEMES
    _, sub_sh = _shares(sub_cnt, len(sub_ids), (20,))
    sub_mu = lag_mat(pd.DataFrame(sub_sh[20]).rolling(120, min_periods=20).mean().to_numpy(np.float32), 20)
    sub_sd = np.maximum(lag_mat(pd.DataFrame(sub_sh[20]).rolling(120, min_periods=20).std().to_numpy(np.float32), 20), 0.002)
    sub_z = ((sub_sh[20] - sub_mu) / sub_sd).astype(np.float32)
    sw2_sub_z = np.full((T_21, K2), np.nan, dtype=np.float32)
    for k_i, wnm in enumerate(sw2_names):
        subs = [sub_to_id[s] for s in SW2_TO_SUBTHEMES.get(wnm, []) if s in sub_to_id]
        if subs:
            with np.errstate(all="ignore"):
                sw2_sub_z[:, k_i] = np.nanmean(sub_z[:, subs], axis=1)
    del sub_cnt, sub_sh, sub_mu, sub_sd, sub_z

    # Keep tables compact on (T_21, K2) (~1 MB each instead of 20x (M21, N)) and expand lazily via _ind()
    sw2_idx = np.where((sw2_21 >= 0) & (sw2_21 < len(sw2_names)), sw2_21, len(sw2_names))
    sw1_idx = np.where((sw1_21 >= 0) & (sw1_21 < len(sw1_names)), sw1_21, len(sw1_names))
    rows_m = np.arange(M21, dtype=np.int32)[:, None]

    tbls = {
        "ind_c20": c2[20], "ind_c30": c2[30], "ind_c120": c2[120],
        "ind_z_20v120": z_20v120, "ind_z_5v60": z_5v60,
        "ind_rat_20v120": rat_20v120, "ind_diff_20m120": diff_20m120,
        "ind_sh30_pct250": sh30_pct250, "ind_sh30_pct500": sh30_pct500,
        "ind_fc_rat20": fc_rat20, "ind_uorg20": sw2_uorg20, "ind_org_hhi20": sw2_org_hhi20,
        "ind_t1_rat20": t1_rat20, "ind_ai_surge": ai_surge, "ind_ov_surge": ov_surge,
        "ind_dp_surge": dp_surge, "ind_ord_surge": ord_surge, "ind_pol_surge": pol_surge,
        "ind_sub_z": sw2_sub_z,
    }
    sw1_z_m = sw1_z[idx_21_req][rows_m, sw1_idx]
    del sw1_z

    def _get(k: str) -> np.ndarray:
        if k == "ind_sw1_z":
            return sw1_z_m
        return tbls[k][idx_21_req][rows_m, sw2_idx]

    del c2, sh2, z_20v120, z_5v60, rat_20v120, diff_20m120, sh30_pct250, sh30_pct500, fc_rat20, t1_rat20, ai_surge, ov_surge, dp_surge, ord_surge, pol_surge, sw2_sub_z, sw2_uorg20, sw2_org_hhi20
    gc.collect()
    return _get


def build_domain3_reports(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    """Build 102 strictly PIT Broker Cold-Start / Revision / Industry-Report 95th factors."""
    t0 = time.time()
    print("[S2-W2B-P2] Building Domain 3 (B3_BrokerIce_IndRep95_Rev, 102 factors)...", flush=True)
    M = int(ds.get("M"))
    ge21_pos = ds["ge21_pos"]
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev
    M21 = len(ge21_pos)
    dates_ev = ctx["dates_ev"]
    cutoff = ctx["cutoff"]
    c6_j = ctx["c6_to_j"]

    if M21 == 0:
        assert collector.keep_names is not None, "Empty 2021+ rows only valid in cache_selected with keep_names"
        empty = np.full((M, N), np.nan, dtype=np.float32)
        for fn in sorted(collector.keep_names):
            if fn.startswith("b3_"):
                era = "2024_plus_eps" if fn in EPS24_FACTORS else "2021_plus_only"
                collector.add(fn, "B3_BrokerIce_IndRep95_Rev", empty, "pre-2021 masked NaN", "continuous", era)
        return

    idx_21_req = ds["idx_21_req"]
    trad_21 = ds["trad_21"]
    ht_21 = ds["ht_21"]
    listed_21 = ds["listed_21"]
    sw1_21 = ds["sw1_21"]
    sw2_21 = ds["sw2_21"]
    vocab = ds.get("vocab")
    dates_req = dates_ev[i21_ev + idx_21_req]
    ge24_mask = dates_req >= "2024-02-01"

    def _emit(nm: str, mat21: np.ndarray, desc: str = "", gr: str = "continuous", eps24: bool = False) -> None:
        full = np.full((M, N), np.nan, dtype=np.float32)
        sub = np.where(ht_21, mat21, np.nan).astype(np.float32)
        if eps24:
            sub[~ge24_mask] = np.nan
        full[ge21_pos] = sub
        collector.add(nm, "B3_BrokerIce_IndRep95_Rev", full, desc, gr, "2024_plus_eps" if eps24 else "2021_plus_only")

    # 1) Stream Guba & Xueqiu and spill to DiskArrayStore right away so peak RSS stays tiny!
    ret_d = _scan_guba_xueqiu_21(ctx, idx_21_req, listed_21, trad_21)
    for k_gx, v_gx in ret_d.items():
        ds.put(f"gx_{k_gx}", v_gx)
    del ret_d
    ds._lru.clear()
    gc.collect()

    # 2) Load Individual Broker Reports (excl 头豹研究院, 00:00:00 -> T+1)
    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=[
            "publish_date", "publish_datetime", "code", "title", "org_name", "org_code",
            "rating_change_code", "is_first_coverage", "eps_pred_y0", "eps_pred_y1", "industry_name", "indv_is_new",
        ],
    )
    pa.default_memory_pool().release_unused()
    br["pdate"] = br["publish_date"].astype(str).str.slice(0, 10)
    br = br[(br["pdate"] <= cutoff) & (br["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
    br["cj"] = br["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    br = br[br["cj"] >= 0].copy()
    br["ei21"] = map_report_dt_to_idx(br["pdate"].to_numpy(object), br["publish_datetime"].to_numpy(object), dates_ev) - i21_ev
    br = br[(br["ei21"] >= 0) & (br["ei21"] < T_21)].reset_index(drop=True)

    ei_a = br["ei21"].to_numpy(np.int32)
    cj_a = br["cj"].to_numpy(np.int32)
    fc_a = br["is_first_coverage"].fillna(False).to_numpy(bool)
    org_nm = br["org_name"].fillna("").astype(str).str.strip().tolist()
    org_key = np.where(br["org_code"].fillna("").astype(str).str.strip() != "", br["org_code"].fillna("").astype(str).str.strip(), org_nm)
    _, org_id_a = np.unique(org_key, return_inverse=True)
    org_id_a = org_id_a.astype(np.int32)

    is_tier1_a = np.array([nm in TIER1_COLD_ORGS for nm in org_nm], dtype=bool)
    is_tail_a = np.array([nm in TAIL_COLD_ORGS for nm in org_nm], dtype=bool)
    is_bulge_a = np.array([nm in BULGE_ORGS for nm in org_nm], dtype=bool)
    is_bout_a = np.array([nm in BOUTIQUE_ORGS for nm in org_nm], dtype=bool)
    is_indv_new_a = (br["indv_is_new"].fillna("").astype(str).str.strip() == "001").to_numpy(bool)
    is_rat_dn_a = (br["rating_change_code"].fillna("").astype(str).str.strip() == "1").to_numpy(bool)
    titles = br["title"].fillna("").astype(str).tolist()

    def _rx_mask(pat: str) -> np.ndarray:
        rx = re.compile(pat)
        return np.array([bool(rx.search(s)) for s in titles], dtype=bool)

    m_depth = _rx_mask(r"(深度|首次覆盖|首次深度|框架)")
    m_ov = _rx_mask(r"(出海|海外|出口|欧美|东南亚|全球化)")
    m_pre = _rx_mask(r"(业绩预告|业绩快报|预增)")
    m_ma = _rx_mask(r"(并购|收购|回购|股权激励)")
    m_ai = _rx_mask(r"(AI|算力|大模型|机器人|光模块|液冷|HBM)")
    m_capex = _rx_mask(r"(扩产|产能|投产|新产线|放量)")
    m_bottle = _rx_mask(r"(国产替代|自主可控|紧缺|涨价|订单饱满|满产)")
    m_beat = _rx_mask(r"(超预期|上调|大幅增长|倍增|大增|扭亏|拐点|业绩高增|加速|放量|景气|创新高)")
    m_miss = _rx_mask(r"(低于预期|不及预期|下调|承压|下滑|下降|亏损|减值)")
    del titles

    # Build event grids on T_21 & slice cleanly
    br_day = np.zeros((T_21, N), dtype=np.float32)
    np.add.at(br_day, (ei_a, cj_a), 1.0)
    fc_day = np.zeros((T_21, N), dtype=np.float32)
    if fc_a.any(): np.add.at(fc_day, (ei_a[fc_a], cj_a[fc_a]), 1.0)

    c180_daily = rolling_sum(br_day, 180, min_p=1)
    c20_daily = rolling_sum(br_day, 20, min_p=1)
    c30_daily = rolling_sum(br_day, 30, min_p=1)
    c60_daily = rolling_sum(br_day, 60, min_p=1)

    c5 = rolling_sum(br_day, 5, min_p=1)[idx_21_req].copy()
    c10 = rolling_sum(br_day, 10, min_p=1)[idx_21_req].copy()
    c15 = rolling_sum(br_day, 15, min_p=1)[idx_21_req].copy()
    c20 = c20_daily[idx_21_req].copy()
    c30 = c30_daily[idx_21_req].copy()
    c60 = c60_daily[idx_21_req].copy()

    c180_p1 = lag_mat(c180_daily, 1, 0.0)[idx_21_req].copy()
    c180_p5 = lag_mat(c180_daily, 5, 0.0)[idx_21_req].copy()
    c180_p7 = lag_mat(c180_daily, 7, 0.0)[idx_21_req].copy()
    c180_p15 = lag_mat(c180_daily, 15, 0.0)[idx_21_req].copy()
    c180_p30 = lag_mat(c180_daily, 30, 0.0)[idx_21_req].copy()

    # Exact days since last report (`silence`)
    silence_daily = np.full((T_21, N), 250.0, dtype=np.float32)
    last_rep = np.full(N, -250.0, dtype=np.float32)
    for t in range(T_21):
        silence_daily[t] = t - last_rep
        hit = br_day[t] > 0
        if hit.any():
            last_rep[hit] = float(t)
    silence_prev = lag_mat(silence_daily, 15, 250.0)[idx_21_req].copy()
    del silence_daily

    # Use cumulative total active reports across listed stocks for share normalization (strictly truncation-invariant)
    listed_full21 = ds["listed_full21"]
    tot_br20 = np.sum(np.where(listed_full21, c20_daily, 0.0), axis=1, keepdims=True)
    sh20_daily = np.where(tot_br20 >= 20.0, c20_daily / np.maximum(tot_br20, 1.0), np.nan).astype(np.float32)
    tot_br30 = np.sum(np.where(listed_full21, c30_daily, 0.0), axis=1, keepdims=True)
    sh30_daily = np.where(tot_br30 >= 30.0, c30_daily / np.maximum(tot_br30, 1.0), np.nan).astype(np.float32)
    del listed_full21
    sh20 = sh20_daily[idx_21_req].copy()
    sh30 = sh30_daily[idx_21_req].copy()
    stk_sh20_p250_d = rolling_rank_pct(sh20_daily, 250, min_p=40)
    stk_sh20_p500 = rolling_rank_pct(sh20_daily, 500, min_p=60)[idx_21_req].copy()
    stk_sh20_p250 = stk_sh20_p250_d[idx_21_req].copy()
    stk_p95_stk = rolling_sum((stk_sh20_p250_d >= 0.90).astype(np.float32), 20, min_p=1)[idx_21_req].copy()
    del sh20_daily, sh30_daily, stk_sh20_p250_d, c20_daily, c30_daily, c60_daily, c180_daily, tot_br20, tot_br30
    gc.collect()

    u30_d = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 30)
    u30 = u30_d[idx_21_req].copy()
    u30_lag1 = lag_mat(u30_d, 1, 0.0)[idx_21_req].copy()
    del u30_d
    u3 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 3)[idx_21_req].copy()
    u7 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 7)[idx_21_req].copy()
    u60 = _exact_unique_org_single(ei_a, cj_a, org_id_a, T_21, N, 60)[idx_21_req].copy()

    fc15 = rolling_sum(fc_day, 15, min_p=1)[idx_21_req].copy()
    fc30 = rolling_sum(fc_day, 30, min_p=1)[idx_21_req].copy()
    fc60 = rolling_sum(fc_day, 60, min_p=1)[idx_21_req].copy()
    del br_day, fc_day

    def _roll_ev(mask_ev: np.ndarray, w: int) -> np.ndarray:
        m = np.zeros((T_21, N), dtype=np.float32)
        if mask_ev.any():
            np.add.at(m, (ei_a[mask_ev], cj_a[mask_ev]), 1.0)
        return rolling_sum(m, w, min_p=1)[idx_21_req].copy()

    # Emit 3A BEFORE computing heavy EPS float64 grids & 15 title arrays!
    t1_15 = _roll_ev(is_tier1_a, 15); tl_15 = _roll_ev(is_tail_a, 15)
    bulge30 = _roll_ev(is_bulge_a, 30); bout30 = _roll_ev(is_bout_a, 30)
    indv15 = _roll_ev(is_indv_new_a, 15); depth15 = _roll_ev(m_depth, 15)

    sw2_r60_21 = ds["sw2_r60_21"].copy()
    _ind = _build_industry_reports_21(ctx, idx_21_req, sw1_21, sw2_21, vocab, sw2_r60_21, trad_21)
    sw2_names = vocab["sw2"]; sw2_to_id = {nm: idx for idx, nm in enumerate(sw2_names)}
    sw1_names = vocab["sw1"]; sw1_to_id = {nm: idx for idx, nm in enumerate(sw1_names)}

    fmv_21 = ds["fmv_21"].copy(); rk_dd60_21 = ds["rk_dd60_21"].copy(); rk_spk5_21 = ds["rk_spk5_21"].copy()
    is_20_21 = ds["is_20_21"].copy()
    ds._lru.clear()

    cold_15 = ((c180_p15 == 0.0) & (c15 >= 1.0)).astype(np.float32)
    cold_30_2_5 = ((c180_p30 == 0.0) & (u30 >= 2.0) & (u30 <= 5.0)).astype(np.float32)
    cold_2nd_day = ((c180_p30 == 0.0) & (u30_lag1 == 1.0) & (u30 >= 2.0)).astype(np.float32)
    cold_soft = ((c180_p30 <= 1.0) & (u30 >= 2.0)).astype(np.float32)
    cold_blend = np.maximum(cold_30_2_5, 0.55 * cold_soft).astype(np.float32)
    rk_br20 = cs_rank_pct(sh20, trad_21); rk_br30 = cs_rank_pct(sh30, trad_21)
    rk_fc30 = cs_rank_pct(fc30, trad_21); rk_ind20 = cs_rank_pct(_ind("ind_z_20v120"), trad_21)

    _emit("b3_cs_180d_first_flag", ((c180_p5 == 0.0) & (c5 >= 1.0)).astype(np.float32), "180d silence -> >=1 report in 5d", "binary")
    _emit("b3_cs_cluster_2to5_30d", cold_30_2_5, "180d silence -> 2..5 distinct orgs in 30d", "binary")
    _emit("b3_cs_trigger_2nd_org", cold_2nd_day, "Cold-start cluster 2nd distinct broker trigger", "binary")
    _emit("b3_cs_small_lt50", cold_15 * (fmv_21 < 50.0).astype(np.float32), "Cold-start small-cap <50yi", "binary")
    _emit("b3_cs_indepth_title", ((c180_p15 == 0.0) & (depth15 >= 1.0)).astype(np.float32), "Cold-start in-depth/first-cov report title", "binary")
    _emit("b3_cs_coord_week_7d", np.where((c180_p7 == 0.0) & (u7 >= 2.0), u7, 0.0).astype(np.float32), "Coordinated 7d multi-broker cold-start burst")
    _emit("b3_cs_accel_30v180", ((c30 + 0.5) / (c180_p30 / 6.0 + 0.5) - 1.0).astype(np.float32), "30d vs prior 180d report acceleration")
    _emit("b3_cs_new_team_indv", ((c180_p15 == 0.0) & (indv15 >= 1.0)).astype(np.float32), "Cold-start newly initiated analyst team (indv_is_new=001)", "binary")
    _emit("b3_cs_anti_routine_ge5", -((c180_p1 >= 5.0) & (fc15 == 0.0)).astype(np.float32), "Veto: routine report on >=5-report stock", "binary")
    _emit("b3_cs_anti_fake_fc", -((fc15 >= 1.0) & (c180_p15 >= 5.0)).astype(np.float32), "Veto: fake first coverage on >=5-report hot stock", "binary")
    tier1_cold15 = ((c180_p15 == 0.0) & (t1_15 >= 1.0)).astype(np.float32)
    _emit("b3_cs_tier1_alpha_org", tier1_cold15, "Tier-1 alpha broker (Guosen/Sinolink/Minsheng) cold-start", "binary")
    _emit("b3_cs_anti_tail_org", -((c180_p15 == 0.0) & (tl_15 >= 1.0) & (t1_15 == 0.0)).astype(np.float32), "Discount: tail cold-start broker only", "binary")
    _emit("b3_cs_boutique_bulge_co", ((bulge30 >= 1.0) & (bout30 >= 1.0)).astype(np.float32), "Bulge bracket + boutique broker 30d co-coverage", "binary")
    _emit("b3_cs_soft_cluster_x_dd60", (0.2 + 0.8 * cold_blend) * rk_dd60_21, "Soft cold-start cluster x dd60 oversold")
    _emit("b3_cs_cluster_x_mid_lt100", (0.2 + 0.8 * cold_blend) * (0.3 + 0.7 * (fmv_21 < 100.0).astype(np.float32)) * rk_dd60_21, "Cold-start cluster x <100yi x dd60")
    _emit("b3_cs_180d_silence_depth", np.log1p(np.maximum(silence_prev, 0.0)) * (0.2 + 0.8 * (c15 >= 1.0).astype(np.float32)), "Prior silence duration before active broker coverage")
    _emit("b3_cs_first_cov_ratio_60", (fc60 / np.maximum(c60, 1.0)).astype(np.float32), "Share of first-coverage notes in 60d")
    _emit("b3_cs_new_orgs_ratio_30", (u30 / np.maximum(c30, 1.0)).astype(np.float32), "Unique-broker-per-report ratio in 30d")
    _emit("b3_cs_cold_x_20cm_spk", (0.2 + 0.8 * cold_blend) * (0.4 + 0.6 * is_20_21) * rk_spk5_21, "Cold-start cluster x 20cm x volume spike")
    sweet_2_8 = ((u60 >= 2.0) & (u60 <= 8.0)).astype(np.float32)
    _emit("b3_cs_sweet_2to8_orgs", sweet_2_8, "2..8 distinct brokers in 60d sweet spot", "binary")
    _emit("b3_cs_anti_gt15_crowd", -np.maximum(u60 - 15.0, 0.0).astype(np.float32), "Crowding penalty above 15 distinct brokers in 60d")
    _emit("b3_cs_cluster_x_ind_warm", (0.2 + 0.8 * cold_blend) * (0.3 + 0.7 * np.nan_to_num(rk_ind20, 0.4)), "Cold-start cluster x positive industry report momentum")
    del t1_15, tl_15, bulge30, bout30, indv15, depth15, silence_prev, u7, u30_lag1, c5, c15, c180_p5, c180_p7, c180_p15, fc15, fc30, fc60, sh20, sh30, u60, is_20_21, rk_spk5_21, rk_ind20, cold_15, cold_2nd_day, cold_soft, cold_blend
    gc.collect()

    # Load SW2 retail lag pct & Guba/Xueqiu from ds, emit 3B and immediately free Guba/Xueqiu arrays!
    heat = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet", columns=["trade_date", "theme_layer", "theme_id", "retail_lag_pct_rank"])
    heat = heat[(heat["trade_date"] <= cutoff) & (heat["theme_layer"] == "SW2")].copy()
    d21_i = {str(d): i for i, d in enumerate(dates_ev[i21_ev:])}
    heat["di"] = heat["trade_date"].map(d21_i).fillna(-1).astype(np.int32)
    heat["ki"] = heat["theme_id"].map(sw2_to_id).fillna(-1).astype(np.int32)
    heat = heat[(heat["di"] >= 0) & (heat["ki"] >= 0)]
    rlrk_tbl = np.full((T_21, len(sw2_names) + 1), np.nan, dtype=np.float32)
    rlrk_tbl[heat["di"].to_numpy(np.int32), heat["ki"].to_numpy(np.int32)] = heat["retail_lag_pct_rank"].to_numpy(np.float32)
    sw2_idx_m = np.where((sw2_21 >= 0) & (sw2_21 < len(sw2_names)), sw2_21, len(sw2_names))
    sw2_rlrk = rlrk_tbl[idx_21_req[:, None], sw2_idx_m]
    del heat, rlrk_tbl, sw2_idx_m

    gb20 = ds["gx_gb_20_pct"].copy(); gb5 = ds["gx_gb_5_pct"].copy()
    xq20 = ds["gx_xq_20"].copy(); rk_xq20 = ds["gx_xq_20_pct"].copy(); rpp_s = ds["gx_rpp_surge"].copy()
    r20_21 = ds["r20_21"].copy(); prev_ldr_21 = ds["prev_ldr_21"].copy()
    ds._lru.clear()

    cold_30_any = ((c180_p30 == 0.0) & (c30 >= 1.0)).astype(np.float32)
    _emit("b3_gb_active_20d_pct", gb20, "Guba 20d post rank strictly within guba_180d > 0")
    _emit("b3_gb_active_5d_pct", gb5, "Guba 5d post rank strictly within guba_180d > 0")
    _emit("b3_cs_x_gb_warm_50_80", cold_30_any * ((gb20 >= 0.50) & (gb20 < 0.80)).astype(np.float32), "Cold-start x Guba warm 50-80th pct sweet spot", "binary")
    _emit("b3_cluster_x_gb_warm_50_80", cold_30_2_5 * ((gb20 >= 0.50) & (gb20 < 0.80)).astype(np.float32), "Cluster 2..5 x Guba warm 50-80th pct", "binary")
    _emit("b3_cs_x_gb_hot80_trap", -(cold_30_any * (gb20 >= 0.80).astype(np.float32)), "Trap veto: cold-start chasing Guba >= 80th pct", "binary")
    _emit("b3_cluster_x_gb_cold_lt50", cold_30_2_5 * (gb20 < 0.50).astype(np.float32), "Patient hold: cluster 2..5 while Guba cold < 50th pct", "binary")
    _emit("b3_br20_minus_gb20_spread", (rk_br20 - gb20).astype(np.float32), "Broker 20d share rank minus Guba 20d active rank")
    post_cl_35_10 = (c30 >= 2.0) & (c180_p30 <= 1.0)
    _emit("b3_post_cluster_gb_surge", (post_cl_35_10 & (gb5 >= 0.70) & (gb20 < 0.85)).astype(np.float32), "Cold cluster awakening into 70-85th Guba surge", "binary")
    _emit("b3_xq_smart_x_cs", (cold_30_any * (np.nan_to_num(xq20, 0.0) >= 1.0) * (gb20 < 0.80)).astype(np.float32), "Xueqiu smart-retail presence + cold-start + quiet Guba", "binary")
    _emit("b3_gb_read_per_post_surge_br", rpp_s * (0.2 + 0.8 * (c10 >= 1.0).astype(np.float32)), "Guba read-per-post 5v60 surge x broker coverage")
    _emit("b3_br20_minus_xq20_spread", (rk_br20 - rk_xq20).astype(np.float32), "Broker 20d share rank minus Xueqiu 20d active rank")
    rk_sp_30 = cs_rank_pct(rk_br30 - gb20, trad_21)
    _emit("b3_br_lead_gb_x_dd60", rk_sp_30 * rk_dd60_21, "Broker-lead minus Guba-lag x dd60 oversold")
    _emit("b3_br_lead_gb_x_prevldr", rk_sp_30 * prev_ldr_21, "Broker-lead minus Guba-lag x prev_leader")
    _emit("b3_fc_lead_gb_x_dd60", cs_rank_pct(rk_fc30 - gb20, trad_21) * rk_dd60_21, "First-cov minus Guba-lag x dd60")
    _emit("b3_retail_blowoff_post_cluster", -((c60 >= 2.0) & (gb5 >= 0.90) & (r20_21 >= 0.25)).astype(np.float32), "Exit trigger: >=90th Guba blowoff after +25% post-coverage run", "binary")
    _emit("b3_br_x_sw2_stealth_combo", (rk_br30 - np.nan_to_num(sw2_rlrk, 0.5)).astype(np.float32), "Stock broker 30d share minus SW2 retail lag pct")
    _emit("b3_tri_inst_minus_ret_gb_xq", ((0.5 * rk_br30 + 0.5 * rk_fc30) - 0.5 * (np.nan_to_num(gb20, 0.5) + np.nan_to_num(rk_xq20, 0.5))).astype(np.float32), "Broker + first-cov minus blended Guba/Xueqiu rank")
    _emit("b3_anti_br_gb_double_hot", -((rk_br30 >= 0.85) & (gb20 >= 0.85)).astype(np.float32), "Penalty: both broker & Guba top 15%", "binary")
    _emit("b3_cs_sweet_x_gb_warm_cont", (0.2 + 0.8 * sweet_2_8) * np.where(np.isfinite(gb20), 1.0 - np.abs(gb20 - 0.65), 0.3).astype(np.float32), "Broker 2..8 orgs x inverted-U Guba 65% sweet spot")
    _emit("b3_gb_read_surge_continuous", cs_rank_pct(rpp_s, trad_21) * (1.0 - 0.5 * np.nan_to_num(gb20, 0.5)), "Guba read/post surge penalized at extreme post crowding")
    del gb5, xq20, rk_xq20, rpp_s, rk_sp_30, cold_30_any, post_cl_35_10, rk_fc30, rk_br30, c10, c180_p30, c60, prev_ldr_21, sweet_2_8, u30
    gc.collect()

    # Now compute 3C Title + Same-FY EPS (with float64 accumulators cleanly isolated!)
    rat_dn20 = _roll_ev(is_rat_dn_a, 20); ov30 = _roll_ev(m_ov, 30); pre5 = _roll_ev(m_pre, 5)
    ma30 = _roll_ev(m_ma, 30); ai20 = _roll_ev(m_ai, 20); cap20 = _roll_ev(m_capex, 20)
    bot30 = _roll_ev(m_bottle, 30); beat30 = _roll_ev(m_beat, 30); miss30 = _roll_ev(m_miss, 30)

    # Same-FY qfq-guarded EPS calculations (strictly masked 2024+!)
    qf_full = load_raw_slice(ctx, "qfq_factor", start_ev=i21_ev)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        sq = np.where(qf_full[:, c0:c1] > 0, qf_full[:, c0:c1], np.nan)
        qf_full[:, c0:c1] = pd.DataFrame(sq).ffill().fillna(1.0).to_numpy(np.float32)
    qf_pt = np.maximum(qf_full[ei_a, cj_a].astype(np.float64), 1e-4)
    del qf_full

    e0_adj = pd.to_numeric(br["eps_pred_y0"], errors="coerce").to_numpy(np.float64) / qf_pt
    e1_adj = pd.to_numeric(br["eps_pred_y1"], errors="coerce").to_numpy(np.float64) / qf_pt
    del qf_pt, br

    # Paired same-broker same-FY revisions (NO cross-year y1/y0 division!)
    pair_rev_sum = np.zeros((T_21, N), dtype=np.float32)
    pair_rev_cnt = np.zeros((T_21, N), dtype=np.float32)
    pair_up_cnt = np.zeros((T_21, N), dtype=np.float32)
    m_e0 = np.isfinite(e0_adj)
    if m_e0.any():
        df_p = pd.DataFrame({
            "cj": cj_a[m_e0], "org": org_id_a[m_e0], "ei": ei_a[m_e0],
            "e0": e0_adj[m_e0], "ord": np.flatnonzero(m_e0),
        }).sort_values(["cj", "org", "ei", "ord"], kind="mergesort")
        pcj, por, pei, pe0 = df_p["cj"].to_numpy(np.int32), df_p["org"].to_numpy(np.int32), df_p["ei"].to_numpy(np.int32), df_p["e0"].to_numpy(np.float64)
        for k in range(1, len(pe0)):
            if pcj[k] == pcj[k - 1] and por[k] == por[k - 1] and 0 < (pei[k] - pei[k - 1]) <= 180 and pe0[k - 1] > 0.03:
                rv = max(-0.8, min(2.0, pe0[k] / pe0[k - 1] - 1.0))
                ei_k, cj_k = int(pei[k]), int(pcj[k])
                pair_rev_sum[ei_k, cj_k] += np.float32(rv)
                pair_rev_cnt[ei_k, cj_k] += 1.0
                if rv > 0.01:
                    pair_up_cnt[ei_k, cj_k] += 1.0
        del df_p, pcj, por, pei, pe0
    pair_s60 = rolling_sum(pair_rev_sum, 60, min_p=1)[idx_21_req].copy()
    pair_c60 = rolling_sum(pair_rev_cnt, 60, min_p=1)[idx_21_req].copy()
    pair_u60 = rolling_sum(pair_up_cnt, 60, min_p=1)[idx_21_req].copy()
    same_rev60 = np.where(pair_c60 >= 1.0, pair_s60 / np.maximum(pair_c60, 1.0), np.nan).astype(np.float32)
    same_up_rat60 = np.where(pair_c60 >= 1.0, pair_u60 / np.maximum(pair_c60, 1.0), np.nan).astype(np.float32)
    del pair_rev_sum, pair_rev_cnt, pair_up_cnt, pair_s60, pair_c60, pair_u60

    e0_sum = np.zeros((T_21, N), dtype=np.float64); e0_cnt = np.zeros((T_21, N), dtype=np.float32)
    e0_sq = np.zeros((T_21, N), dtype=np.float64)
    e1_sum = np.zeros((T_21, N), dtype=np.float64); e1_cnt = np.zeros((T_21, N), dtype=np.float32)
    if m_e0.any():
        np.add.at(e0_sum, (ei_a[m_e0], cj_a[m_e0]), e0_adj[m_e0])
        np.add.at(e0_sq, (ei_a[m_e0], cj_a[m_e0]), e0_adj[m_e0] ** 2)
        np.add.at(e0_cnt, (ei_a[m_e0], cj_a[m_e0]), 1.0)
    m_e1 = np.isfinite(e1_adj)
    if m_e1.any():
        np.add.at(e1_sum, (ei_a[m_e1], cj_a[m_e1]), e1_adj[m_e1])
        np.add.at(e1_cnt, (ei_a[m_e1], cj_a[m_e1]), 1.0)
    e0_day = np.where(e0_cnt > 0, e0_sum / np.maximum(e0_cnt, 1.0), np.nan).astype(np.float32)
    e1_day = np.where(e1_cnt > 0, e1_sum / np.maximum(e1_cnt, 1.0), np.nan).astype(np.float32)

    e0_med30 = rolling_median(e0_day, 30, min_p=1)[idx_21_req].copy()
    e0_med60 = rolling_median(e0_day, 60, min_p=1)[idx_21_req].copy()
    e0_pri60_180 = lag_mat(rolling_median(e0_day, 120, min_p=1), 60)[idx_21_req].copy()
    e1_med60 = rolling_median(e1_day, 60, min_p=1)[idx_21_req].copy()
    e1_pri60_180 = lag_mat(rolling_median(e1_day, 120, min_p=1), 60)[idx_21_req].copy()

    # Cross-broker 60d dispersion
    s0_60 = rolling_sum(e0_sum.astype(np.float32), 60, min_p=1)[idx_21_req].copy()
    sq0_60 = rolling_sum(e0_sq.astype(np.float32), 60, min_p=1)[idx_21_req].copy()
    n0_60 = rolling_sum(e0_cnt, 60, min_p=1)[idx_21_req].copy()
    del e0_sum, e0_sq, e0_cnt, e1_sum, e1_cnt, e0_day, e1_day, e0_adj, e1_adj, ei_a, cj_a, org_id_a
    gc.collect()

    mu0_60 = np.where(n0_60 >= 3.0, s0_60 / np.maximum(n0_60, 1.0), np.nan)
    var0_60 = np.maximum(np.where(n0_60 >= 3.0, sq0_60 / np.maximum(n0_60, 1.0) - mu0_60 ** 2, np.nan), 0.0)
    eps_disp = np.where(n0_60 >= 3.0, np.sqrt(var0_60) / np.maximum(np.abs(e0_med60), 0.05), np.nan).astype(np.float32)
    del s0_60, sq0_60, n0_60, mu0_60, var0_60

    def _safe_rev(cur: np.ndarray, prev: np.ndarray) -> np.ndarray:
        ok = np.isfinite(cur) & np.isfinite(prev) & (prev > 0.03)
        return np.where(ok, np.clip(cur / np.where(ok, prev, 1.0) - 1.0, -0.8, 2.0), np.nan).astype(np.float32)

    eps_rev_30v180 = _safe_rev(e0_med30, e0_pri60_180)
    eps_rev_60v180 = _safe_rev(e0_med60, e0_pri60_180)
    eps1_rev_60v180 = _safe_rev(e1_med60, e1_pri60_180)
    del e0_med30, e0_med60, e0_pri60_180, e1_med60, e1_pri60_180

    # 3) Setup sector masks & emit 3C + 3D
    r60_21 = ds["r60_21"].copy()
    in_sw2_r20_21 = ds["in_sw2_r20_21"].copy()
    ds._lru.clear()
    gc.collect()

    s2c = np.where((sw2_21 >= 0) & (sw2_21 < len(sw2_names)), sw2_21, len(sw2_names))
    is_classA = np.isin(s2c, [sw2_to_id[x] for x in CLASS_A_SW2 if x in sw2_to_id])
    is_classB = np.isin(s2c, [sw2_to_id[x] for x in CLASS_B_SW2 if x in sw2_to_id])
    is_tmt_w = np.isin(s2c, [sw2_to_id[x] for x in TMT_WHITE_SW2 if x in sw2_to_id])
    is_cyc_v = np.isin(s2c, [sw2_to_id[x] for x in ADVMFG_CYC_VETO_SW2 if x in sw2_to_id])
    s1c = np.where((sw1_21 >= 0) & (sw1_21 < len(sw1_names)), sw1_21, len(sw1_names))
    is_tmt_sw1 = np.isin(s1c, [sw1_to_id[x] for x in ("电子", "通信", "计算机", "传媒") if x in sw1_to_id])
    del s2c, s1c

    # === 3C: Title Theme, Class A/B Conditioning & 2024+ Same-FY EPS (25 factors) ===
    earn_mo = np.array([int(d[5:7]) in (3, 4, 8, 10) for d in dates_req], dtype=bool)[:, None]
    t_surp = ((beat30 - miss30) / np.maximum(c30, 1.0)).astype(np.float32)

    _emit("b3_title_overseas_30d", np.minimum(ov30, 3.0).astype(np.float32), "Overseas/export broker report title count 30d")
    _emit("b3_title_overseas_x_dd60", (0.2 + 0.8 * (ov30 >= 1.0).astype(np.float32)) * rk_dd60_21, "Overseas/export theme x dd60 oversold")
    _emit("b3_title_anti_preann_fade", -((pre5 >= 1.0) & (c180_p1 >= 3.0)).astype(np.float32), "Sell-the-fact veto: post-preannounce note on covered stock", "binary")
    _emit("b3_title_ma_buyback_30d", (ma30 >= 1.0).astype(np.float32), "M&A / buyback / equity incentive title flag", "binary")
    _emit("b3_title_ai_noncrowd", ((ai20 >= 1.0) & (rk_br20 < 0.90)).astype(np.float32), "AI/compute/robotics title below p90 report crowding", "binary")
    _emit("b3_title_capex_expand_lowr60", ((cap20 >= 1.0) & (r60_21 < 0.15)).astype(np.float32), "Capacity expansion title before 15% 60d run", "binary")
    _emit("b3_title_bottleneck_30d", np.minimum(bot30, 3.0).astype(np.float32), "Supply-chain bottleneck (国产替代/涨价/满产) title count 30d")
    _emit("b3_title_net_surprise_ratio", t_surp, "Broker title net surprise (beat - miss)/total 30d")
    _emit("b3_title_net_surprise_lowr60", t_surp * (0.2 + 0.8 * (r60_21 < 0.15).astype(np.float32)), "Title net surprise gated by r60 < 15%")
    _emit("b3_earn_month_surprise", (earn_mo & (beat30 >= 1.0) & (r60_21 < 0.15)).astype(np.float32), "Statutory earnings month beat title with r60 < 15%", "binary")
    _emit("b3_anti_vacuum_soft_up", -((~earn_mo) & (beat30 >= 1.0) & (c180_p1 >= 5.0)).astype(np.float32), "Veto: vacuum-month soft upgrade on >=5-report stock", "binary")
    _emit("b3_anti_rating_downgrade", -(rat_dn20 >= 1.0).astype(np.float32), "Explicit rating downgrade (code=1) 20d veto", "binary")
    _emit("b3_classA_title_up_confirm", (is_classA & (beat30 >= 1.0) & (r60_21 < 0.25)).astype(np.float32), "Class A trend sector beat title with r60 < 25%", "binary")
    _emit("b3_anti_classB_title_chase", -(is_classB & (beat30 >= 1.0) & (r60_21 >= 0.20)).astype(np.float32), "Veto: Class B cyclical beat chase with r60 >= 20%", "binary")
    _emit("b3_anti_classA_title_miss", -(is_classA & (miss30 >= 1.0)).astype(np.float32), "Veto: Class A trend sector miss/downgrade title", "binary")

    # 10 strictly 2024+ numerical same-FY EPS factors
    eps_up_sig = (same_rev60 >= 0.05) | (eps_rev_60v180 >= 0.05)
    _emit("b3_eps_same_broker_rev60", same_rev60, "2024+ Same-broker same-FY qfq-guarded EPS revision 60d", eps24=True)
    _emit("b3_eps_same_broker_up_rat60", same_up_rat60, "2024+ Same-broker paired upward EPS rev ratio 60d", eps24=True)
    _emit("b3_eps_med_rev_30v180", eps_rev_30v180, "2024+ Consensus FY26E EPS 30d vs 60-180d rev", eps24=True)
    _emit("b3_eps_med_rev_60v180", eps_rev_60v180, "2024+ Consensus FY26E EPS 60d vs 60-180d rev", eps24=True)
    _emit("b3_eps_y1_rev_60v180", eps1_rev_60v180, "2024+ Consensus FY27E EPS 60d vs 60-180d rev", eps24=True)
    _emit("b3_eps_dispersion_neg", -eps_disp, "2024+ Negative cross-broker EPS forecast dispersion", eps24=True)
    _emit("b3_eps_classA_up_confirm", np.where(is_classA & (same_rev60 >= 0.05) & (r60_21 < 0.25), 1.0, 0.0).astype(np.float32), "2024+ Class A numerical EPS upgrade confirmation", "binary", eps24=True)
    _emit("b3_anti_classB_eps_chase", -np.where(is_classB & (same_rev60 >= 0.05) & (r60_21 >= 0.20), 1.0, 0.0).astype(np.float32), "2024+ Class B cyclical EPS upgrade chase veto", "binary", eps24=True)
    _emit("b3_anti_ret60_beat_exhaust", -np.where(eps_up_sig & (r60_21 >= 0.30), 1.0, 0.0).astype(np.float32), "2024+ Ret60>=30% EPS beat exhaustion veto", "binary", eps24=True)
    _emit("b3_eps_rev_x_dd60", cs_rank_pct(eps_rev_60v180, trad_21) * rk_dd60_21, "2024+ EPS revision rank x dd60 oversold", eps24=True)
    del same_rev60, same_up_rat60, eps_rev_30v180, eps_rev_60v180, eps1_rev_60v180, eps_disp, eps_up_sig, ma30, ai20, cap20, bot30, pre5, miss30, t_surp, earn_mo
    gc.collect()

    # === 3D: Stock & Industry P95 Crowding Escape + De-Drifted Industry Reports (35 factors) ===
    trip_kill = (c20 >= 3.0) & (stk_sh20_p250 >= 0.95) & (r60_21 >= 0.30) & (gb20 >= 0.80)
    _emit("b3_stk_p95_250d_ret60_top", -((c20 >= 3.0) & (stk_sh20_p250 >= 0.95) & (r60_21 >= 0.30)).astype(np.float32), "Stock report share p95 (250d) + ret60>=30% top escape", "binary")
    _emit("b3_stk_triple_crowd_kill", -trip_kill.astype(np.float32), "Triple crowding kill-switch (p95 + ret60>=30% + Guba>=80%)", "binary")
    _emit("b3_stk_p95_cnt5_sat", -((c20 >= 5.0) & (stk_sh20_p250 >= 0.95)).astype(np.float32), "Stock >=5 reports at 250d p95 saturation veto", "binary")
    _emit("b3_stk_p95_500d_ext", -((c20 >= 4.0) & (stk_sh20_p500 >= 0.95) & (r60_21 >= 0.25)).astype(np.float32), "Stock report share 500d p95 + ret60>=25% veto", "binary")
    _emit("b3_stk_conc_over_ind", -np.where((c20 >= 5.0) & (r60_21 >= 0.25), c20 / np.maximum(_ind("ind_c20"), 1.0), 0.0).astype(np.float32), "Single-stock crowding concentration vs SW2 after +25% run")
    _emit("b3_stk_3d_pileup_veto", -((u3 >= 6.0) & (r20_21 >= 0.15)).astype(np.float32), "3-day >=6 org pileup after +15% run veto", "binary")
    _emit("b3_stk_p95_streak_decay", -(stk_p95_stk * (r60_21 >= 0.20).astype(np.float32)), "Sustained >90th stock crowding duration penalty")

    iz = _ind("ind_z_20v120")
    ic20 = _ind("ind_c20"); ic30 = _ind("ind_c30"); ic120 = _ind("ind_c120")
    ip95_250 = _ind("ind_sh30_pct250")
    _emit("b3_ind_tmt_20v120_z", np.where(is_tmt_sw1 & (ic120 >= 10.0) & (ic20 >= 5.0), iz, 0.0).astype(np.float32), "TMT-only SW2 de-drifted 20v120 ind-rep Z")
    _emit("b3_ind_nontmt_contrarian", -np.where((~is_tmt_sw1) & (ic120 >= 10.0), _ind("ind_rat_20v120"), 1.0).astype(np.float32), "Non-TMT SW2 ind-rep 20v120 contrarian penalty")
    _emit("b3_ind_20m120_diff_neg", -_ind("ind_diff_20m120"), "Negative SW2 ind-rep share 20d minus 120d")
    _emit("b3_ind_5v60_z_neg", -_ind("ind_z_5v60"), "Negative SW2 ind-rep fast 5v60 Z (chase filter)")
    _emit("b3_ind_sw1_share_20v120_z", _ind("ind_sw1_z"), "SW1 31-sector ind-rep share 20v120 Z")
    _emit("b3_ind_subtheme_20v120_z", _ind("ind_sub_z"), "60 SubTheme ind-rep share 20v120 Z")
    _emit("b3_ind_neglect_rebound", ((ic120 >= 10.0) & (iz <= -0.75) & (sw2_r60_21 < 0.0)).astype(np.float32), "Neglected oversold SW2 industry contrarian flag", "binary")
    _emit("b3_ind_tmt_whitelist_surge", np.where(is_tmt_w & (iz >= 1.0) & (ic20 >= 5.0), iz, 0.0).astype(np.float32), "High-beta TMT/Defense whitelist ind-rep surge")
    _emit("b3_anti_advmfg_cyc_surge", -(is_cyc_v & (iz >= 1.0) & (ic20 >= 5.0)).astype(np.float32), "Veto: cyclical/consumer slow ind-rep late surge", "binary")
    fc_ind20 = _ind("ind_fc_rat20")
    _emit("b3_ind_fc_burst_ratio20", np.where(ic20 >= 3.0, fc_ind20, 0.0).astype(np.float32), "Industry first-coverage report share in 20d")
    _emit("b3_ind_boutique_le3_surge", ((iz >= 1.0) & (ic20 >= 5.0) & (_ind("ind_uorg20") <= 3.0)).astype(np.float32), "Narrow <=3 house boutique ind-rep surge", "binary")
    _emit("b3_ind_anti_herding_ge6", -((iz >= 1.0) & (ic20 >= 5.0) & (_ind("ind_uorg20") >= 6.0)).astype(np.float32), "Herding penalty: >=6 houses piling into SW2", "binary")
    _emit("b3_ind_org_hhi_20d", np.where((ic20 >= 5.0) & (iz >= 1.0), _ind("ind_org_hhi20"), np.nan).astype(np.float32), "Broker HHI inside surging SW2 ind-reps")
    _emit("b3_ind_title_ai_surge", np.where(ic20 >= 5.0, _ind("ind_ai_surge"), 0.0).astype(np.float32), "SW2 AI/compute ind-rep title share 20m120")
    _emit("b3_ind_title_overseas_surge", np.where(ic20 >= 5.0, _ind("ind_ov_surge"), 0.0).astype(np.float32), "SW2 overseas/export ind-rep title share 20m120")
    _emit("b3_ind_anti_depth_framework", -((iz >= 1.0) & (ic20 >= 5.0) & (_ind("ind_dp_surge") >= 0.10)).astype(np.float32), "Lagging industry framework/depth consensus trap", "binary")
    _emit("b3_ind_anti_order_ramp", -((iz >= 1.0) & (ic20 >= 5.0) & (_ind("ind_ord_surge") >= 0.10)).astype(np.float32), "Lagging industry order/capex ramp consensus trap", "binary")
    _emit("b3_ind_title_policy_surge", np.where(ic20 >= 5.0, _ind("ind_pol_surge"), 0.0).astype(np.float32), "SW2 policy-catalyst ind-rep title share 20m120")
    _emit("b3_ind_anti_tier1_dom", -np.where(ic20 >= 5.0, _ind("ind_t1_rat20"), np.nan).astype(np.float32), "Negative Tier-1 share (big houses lag boutique discovery)")

    _emit("b3_ind_p95_blowoff_exit", -((ip95_250 >= 0.95) & (ic30 >= 5.0) & (sw2_r60_21 >= 0.25) & (sw2_rlrk >= 0.70)).astype(np.float32), "Crown-jewel SW2 ind-rep p95 + ret60>=25% + retail>=70% escape", "binary")
    _emit("b3_ind_p95_warn_ge15", -((ip95_250 >= 0.95) & (ic30 >= 5.0) & (sw2_r60_21 >= 0.15)).astype(np.float32), "SW2 ind-rep 250d p95 warning zone ret60 >= 15%", "binary")
    _emit("b3_ind_p95_500d_top", -((_ind("ind_sh30_pct500") >= 0.95) & (ic30 >= 5.0) & (sw2_r60_21 >= 0.25) & (sw2_rlrk >= 0.70)).astype(np.float32), "SW2 ind-rep 500d p95 slow-cycle blowoff exit", "binary")
    _emit("b3_ind_p95_continuous_crowd", -(np.clip((ip95_250 - 0.80) / 0.20, 0.0, 1.0) * np.clip((sw2_r60_21 - 0.10) / 0.20, 0.0, 1.0) * (0.5 + 0.5 * np.nan_to_num(sw2_rlrk, 0.5))).astype(np.float32), "Smooth SW2 ind-rep crowding top risk")
    _emit("b3_ind_p95_bottom_benign", ((ip95_250 >= 0.95) & (ic30 >= 5.0) & (sw2_r60_21 < 0.0)).astype(np.float32), "Benign policy-bottom research spike (ret60 < 0)", "binary")

    pos_ind = (is_tmt_sw1 & (iz >= 1.0) & (ic20 >= 5.0)) | ((ic20 >= 3.0) & (fc_ind20 >= 0.15))
    _emit("b3_ind_pos_mid_lt100_40_80", (pos_ind & (fmv_21 < 100.0) & (in_sw2_r20_21 >= 0.40) & (in_sw2_r20_21 <= 0.80)).astype(np.float32), "Positive ind-rep x <100yi x 40-80% mid-momentum", "binary")
    _emit("b3_ind_pos_laggard_bot20", (pos_ind & (in_sw2_r20_21 <= 0.20)).astype(np.float32), "Positive ind-rep x bottom-20% sector catchup", "binary")
    _emit("b3_ind_anti_pos_top20_chase", -(pos_ind & (in_sw2_r20_21 >= 0.80)).astype(np.float32), "Veto: chasing top-20% 20d winners inside positive industry wave", "binary")

    w3_score = np.clip(
        8.0 * cold_30_2_5
        + 4.0 * tier1_cold15
        + 4.0 * (ov30 >= 1.0).astype(np.float32)
        + 4.0 * (is_classA & (beat30 >= 1.0) & (r60_21 < 0.25)).astype(np.float32)
        - 10.0 * trip_kill.astype(np.float32)
        - 6.0 * (rat_dn20 >= 1.0).astype(np.float32),
        0.0, 20.0,
    ).astype(np.float32)
    _emit("b3_w3_upgraded_auth_score", w3_score, "S2/S3 W3 Upgraded Broker Authenticity Score [0..20]")

    gc.collect()
    check_mem("W2B_P2_Domain3")
    print(f"[S2-W2B-P2 D3 DONE] {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)
