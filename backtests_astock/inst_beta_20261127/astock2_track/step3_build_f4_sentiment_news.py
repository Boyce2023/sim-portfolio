#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 3 (Grid-to-Yearly-Parquet < 1.2 GB Peak RSS + Q8 #3 & #4 Compliant):
Build Family 4 (F4_SENTIMENT_NEWS, ~68 factors):
- Xueqiu (created_time_str < 09:20, causal coverage mask!)
- Guba (pub_time < 09:20, causal coverage mask! NEVER fake 0 in 2025 gap!)
- Community (astock_community_5y_pit.db, eastmoney vs smart_comm)
- Flash News (2.45M rows uniform 2021-2026 full-market) + News PIT (108k rows)
"""
import argparse
import gc
import json
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TRACK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

import _common_2b as cm

RE_XQ_FUND = re.compile(r"估值|壁垒|订单|产能|景气|财报|ROE|现金流|毛利率|扩产|出海|市占率|盈利|业绩")
RE_XQ_POS = re.compile(r"低估|龙头|高增长|超预期|景气|护城河|加仓|突破|上修|满产|涨价|强逻辑")
RE_XQ_NEG = re.compile(r"高估|见顶|减持|暴雷|亏损|衰退|承压|风险|下修|不及预期|内卷|价格战")

RE_GB_FOMO = re.compile(r"涨停|连板|起飞|牛逼|满仓|梭哈|妖股|翻倍|暴涨|一字板|龙头|吃肉|主升浪")
RE_GB_PANIC = re.compile(r"跌停|完蛋|割肉|退市|暴雷|跑路|崩盘|腰斩|核按钮|被套|跳水|大面")

RE_FN_POS = re.compile(r"大涨|涨停|中标|签约|突破|获批|量产|满产|涨价|超预期|增持|回购|预增|创新高|订单")
RE_FN_NEG = re.compile(r"大跌|跌停|立案|处罚|问询|减持|亏损|暴雷|下修|违约|诉讼|警示|终止|退市")
RE_CODE6 = re.compile(r"(?<!\d)([0369]\d{5})(?!\d)")
GENERIC_3CHAR_BAD = {"人工智能", "新能源汽车", "半导体", "房地产", "新能源", "互联网", "电子信息", "生物医药", "新材料"}


def slice_cs_yr(cs: np.ndarray, windows: tuple[int, ...], y_di: np.ndarray, y_si: np.ndarray) -> dict[int, np.ndarray]:
    hi = cs[y_di, y_si]
    out = {}
    for w in windows:
        idx_lo = y_di - w
        v = idx_lo >= 0
        lo = np.zeros_like(hi)
        lo[v] = cs[idx_lo[v], y_si[v]]
        out[w] = (hi - lo).astype(np.float32)
    return out


def cov_mask_2d(grid_2d: np.ndarray, win: int, min_active: int) -> np.ndarray:
    cs = np.cumsum(grid_2d, axis=0, dtype=np.float64)
    rw = cs.copy()
    if win < grid_2d.shape[0]: rw[win:] = cs[win:] - cs[:-win]
    act = rw > 0
    cov = act & (act.sum(axis=1, keepdims=True) >= min_active)
    del cs, rw, act
    return cov


def _worker_scan_xq_gb(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    n_d = len(cal_dates)
    d_start = int(np.searchsorted(cal_dates, "2020-07-01"))
    m_d = n_d - d_start

    univ21 = pd.read_parquet(cm.CACHE_DIR / f"univ_{tag}.parquet", columns=["c6"], filters=[("dt", ">=", "2021-01-04")])
    stocks = sorted(univ21["c6"].unique())
    del univ21
    c6_to_s = {c: i for i, c in enumerate(stocks)}
    n_s = len(stocks)

    def mk(): return np.zeros((m_d, n_s), dtype=np.float32)
    grids = {k: mk() for k in ("xq_cnt", "xq_inter", "xq_long", "xq_fund", "xq_pos", "xq_neg",
                               "gb_cnt", "gb_read", "gb_cmt", "gb_fomo", "gb_panic")}

    cx = cm.sqlite_ro(cm.DATA_DIR / "xueqiu_guba_5y_pit.db")
    cur_x = cx.execute("SELECT symbol, created_time_str, text, reply_count, retweet_count, fav_count FROM xueqiu_posts WHERE created_time_str >= '2020-07-01' AND substr(created_time_str,1,10)<=?", (cutoff,))
    bx = cur_x.fetchmany(20000)
    while bx:
        av = cm.map_pub_dt_to_avail_idx(np.array([r[1] or "" for r in bx], dtype=object), cal_dates)
        for i, r in enumerate(bx):
            d_i = int(av[i])
            if d_i < d_start or d_i >= n_d: continue
            si = c6_to_s.get(str(r[0]).zfill(6))
            if si is None: continue
            di = d_i - d_start; txt = str(r[2] or "")
            inter = float((r[5] or 0) + 2 * (r[3] or 0) + 2 * (r[4] or 0))
            grids["xq_cnt"][di, si] += 1.0
            grids["xq_inter"][di, si] += np.log1p(max(0.0, inter))
            if len(txt) >= 200: grids["xq_long"][di, si] += 1.0
            if RE_XQ_FUND.search(txt): grids["xq_fund"][di, si] += 1.0
            if RE_XQ_POS.search(txt): grids["xq_pos"][di, si] += 1.0
            if RE_XQ_NEG.search(txt): grids["xq_neg"][di, si] += 1.0
        bx = cur_x.fetchmany(20000)

    cur_g = cx.execute("SELECT sec_code, pub_time, title, read_cnt, comment_cnt FROM guba_posts WHERE pub_time >= '2020-07-01' AND substr(pub_time,1,10)<=?", (cutoff,))
    bg = cur_g.fetchmany(50000)
    while bg:
        av = cm.map_pub_dt_to_avail_idx(np.array([r[1] or "" for r in bg], dtype=object), cal_dates)
        for i, r in enumerate(bg):
            d_i = int(av[i])
            if d_i < d_start or d_i >= n_d: continue
            si = c6_to_s.get(str(r[0]).zfill(6))
            if si is None: continue
            di = d_i - d_start; title = str(r[2] or "")
            grids["gb_cnt"][di, si] += 1.0
            grids["gb_read"][di, si] += np.log1p(max(0.0, float(r[3] or 0)))
            grids["gb_cmt"][di, si] += np.log1p(max(0.0, float(r[4] or 0)))
            if RE_GB_FOMO.search(title): grids["gb_fomo"][di, si] += 1.0
            if RE_GB_PANIC.search(title): grids["gb_panic"][di, si] += 1.0
        bg = cur_g.fetchmany(50000)
    cx.close()
    np.savez_compressed(cm.CACHE_DIR / f"_tmp_f4_xqgb_{tag}.npz", **grids)
    cm.check_mem_guard("F4 scan xq & gb")
    print(f"[F4 Scan XQ/GB] Saved in {time.time()-t0:.1f}s | RSS={cm.rss_mb()} MB", flush=True)


def build_pit_name_matcher(cutoff: str, cal_dates: np.ndarray, c6_to_s: dict[str, int], valid_c6: set[str]):
    name_first: dict[tuple[str, int], int] = {}

    def add_nm(raw_nm: str, c6: str, di: int):
        if c6 not in valid_c6: return
        si = c6_to_s.get(c6)
        if si is None: return
        nm = raw_nm.strip().replace(" ", "").replace("Ａ", "A")
        for pref in ("*ST", "ST", "SST", "S*ST", "XD", "XR", "DR", "N", "C"):
            if nm.startswith(pref) and len(nm) > len(pref) + 2: nm = nm[len(pref):]
        if nm.endswith("A") and len(nm) >= 4: nm = nm[:-1]
        if len(nm) < 3 or nm in GENERIC_3CHAR_BAD: return
        key = (nm, si)
        if key not in name_first or di < name_first[key]: name_first[key] = di

    cn = cm.sqlite_ro(cm.DATA_DIR / "cninfo_notices_5y_pit.db")
    for c6, nm, pdt in cn.execute("SELECT DISTINCT sec_code, sec_name, substr(pub_datetime_cst,1,10) FROM notices WHERE substr(pub_datetime_cst,1,10)<=?", (cutoff,)).fetchall():
        if nm and pdt: add_nm(str(nm), str(c6).zfill(6), int(np.searchsorted(cal_dates, pdt, side="left")))
    cn.close()
    ci = cm.sqlite_ro(cm.DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    for c6, nm, pdt in ci.execute("SELECT DISTINCT sec_code, sec_name, substr(pub_datetime_cst,1,10) FROM ir_qa WHERE substr(pub_datetime_cst,1,10)<=?", (cutoff,)).fetchall():
        if nm and pdt: add_nm(str(nm), str(c6).zfill(6), int(np.searchsorted(cal_dates, pdt, side="left")))
    ci.close()
    for kp in (cm.DATA_DIR / "kpl_plates_2016_2021.jsonl", cm.DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"):
        if not kp.exists(): continue
        with open(kp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip(): continue
                obj = json.loads(ln); dt = str(obj.get("date", ""))[:10]
                if dt > cutoff: continue
                di = int(np.searchsorted(cal_dates, dt, side="left"))
                for pl in obj.get("plates", []):
                    for st in pl.get("stocks", []):
                        if isinstance(st, list) and len(st) >= 2: add_nm(str(st[1]), str(st[0]).zfill(6), di)
    csrc = pd.read_csv(cm.DATA_DIR / "csrc_industry_pit_clean.csv")
    for r in csrc.itertuples(index=False):
        sd = str(r.start_date)[:10]
        if sd <= cutoff and pd.notna(r.code_name):
            add_nm(str(r.code_name), str(r.sec_code).zfill(6), int(np.searchsorted(cal_dates, sd, side="left")))

    p2_map: dict[str, list[tuple[str, int, int]]] = {}
    for (nm, si), fdi in name_first.items(): p2_map.setdefault(nm[:2], []).append((nm, si, fdi))
    return p2_map


def _worker_scan_comm_news(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    n_d = len(cal_dates)
    d_start = int(np.searchsorted(cal_dates, "2020-07-01"))
    m_d = n_d - d_start

    univ21 = pd.read_parquet(cm.CACHE_DIR / f"univ_{tag}.parquet", columns=["c6"], filters=[("dt", ">=", "2021-01-04")])
    stocks = sorted(univ21["c6"].unique())
    del univ21
    valid_c6 = set(stocks); c6_to_s = {c: i for i, c in enumerate(stocks)}
    n_s = len(stocks)

    def mk(): return np.zeros((m_d, n_s), dtype=np.float32)
    grids = {k: mk() for k in ("em_cnt", "em_like", "sc_cnt", "sc_inter", "sc_long",
                               "fn_cnt", "fn_pos", "fn_neg", "np_cnt", "np_pos", "np_neg")}

    cc = cm.sqlite_ro(cm.DATA_DIR / "astock_community_5y_pit.db")
    cur_c = cc.execute("SELECT source, symbol, pub_datetime_cst, title, text, reply_count, like_count, retweet_count FROM community_posts WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst,1,10)<=?", (cutoff,))
    bc = cur_c.fetchmany(30000)
    while bc:
        av = cm.map_pub_dt_to_avail_idx(np.array([r[2] or "" for r in bc], dtype=object), cal_dates)
        for i, r in enumerate(bc):
            d_i = int(av[i])
            if d_i < d_start or d_i >= n_d: continue
            si = c6_to_s.get(str(r[1]).zfill(6))
            if si is None: continue
            di = d_i - d_start; src = str(r[0] or "")
            inter = float((r[6] or 0) + 2 * (r[5] or 0) + 2 * (r[7] or 0))
            if "guba" in src:
                grids["em_cnt"][di, si] += 1.0; grids["em_like"][di, si] += np.log1p(max(0.0, inter))
            else:
                grids["sc_cnt"][di, si] += 1.0; grids["sc_inter"][di, si] += np.log1p(max(0.0, inter))
                if len(str(r[4] or "")) >= 200: grids["sc_long"][di, si] += 1.0
        bc = cur_c.fetchmany(30000)
    cc.close()

    p2_map = build_pit_name_matcher(cutoff, cal_dates, c6_to_s, valid_c6)
    p2_keys = set(p2_map.keys())

    def scan_news_stream(cur, is_flash: bool):
        bn = cur.fetchmany(25000)
        while bn:
            av = cm.map_pub_dt_to_avail_idx(np.array([r[0] or "" for r in bn], dtype=object), cal_dates)
            for i, r in enumerate(bn):
                d_i = int(av[i])
                if d_i < d_start or d_i >= n_d: continue
                di = d_i - d_start; txt = f"{r[1] or ''} {r[2] or ''}"
                L = len(txt)
                if L < 3: continue
                matched_sis: set[int] = set()
                for m_c in RE_CODE6.finditer(txt):
                    si = c6_to_s.get(m_c.group(1))
                    if si is not None: matched_sis.add(si)
                for k in range(L - 2):
                    p2 = txt[k : k + 2]
                    if p2 in p2_keys:
                        for nm, si, fdi in p2_map[p2]:
                            if d_i >= fdi and txt.startswith(nm, k): matched_sis.add(si)
                if not matched_sis: continue
                is_pos = bool(RE_FN_POS.search(txt)); is_neg = bool(RE_FN_NEG.search(txt))
                kc, kp, kn = ("fn_cnt", "fn_pos", "fn_neg") if is_flash else ("np_cnt", "np_pos", "np_neg")
                for si in matched_sis:
                    grids[kc][di, si] += 1.0
                    if is_pos: grids[kp][di, si] += 1.0
                    if is_neg: grids[kn][di, si] += 1.0
            bn = cur.fetchmany(25000)

    cf = cm.sqlite_ro(cm.DATA_DIR / "flash_news_5y_pit.db")
    scan_news_stream(cf.execute("SELECT pub_datetime_cst, title, content FROM flash_news WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst,1,10)<=?", (cutoff,)), True)
    cf.close()
    cn_p = cm.sqlite_ro(cm.DATA_DIR / "astock_news_5y_pit.db")
    scan_news_stream(cn_p.execute("SELECT pub_datetime_cst, title, content FROM news_pit WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst,1,10)<=?", (cutoff,)), False)
    cn_p.close()
    del p2_map, p2_keys

    np.savez_compressed(cm.CACHE_DIR / f"_tmp_f4_news_{tag}.npz", **grids)
    cm.check_mem_guard("F4 scan comm & news")
    print(f"[F4 Scan News] Saved in {time.time()-t0:.1f}s | RSS={cm.rss_mb()} MB", flush=True)


def _worker_write_f4(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    d_start = int(np.searchsorted(cal_dates, "2020-07-01"))
    univ_path = cm.CACHE_DIR / f"univ_{tag}.parquet"

    cal_all_stocks = set()
    for b in pq.ParquetFile(univ_path).iter_batches(batch_size=500_000, columns=["dt", "c6"]):
        bdf = b.to_pandas()
        sub = bdf[bdf["dt"] >= "2021-01-04"]
        if not sub.empty: cal_all_stocks.update(sub["c6"].unique())
    stocks = sorted(cal_all_stocks)
    c6_to_s = {c: i for i, c in enumerate(stocks)}

    npz1 = np.load(cm.CACHE_DIR / f"_tmp_f4_xqgb_{tag}.npz")
    npz2 = np.load(cm.CACHE_DIR / f"_tmp_f4_news_{tag}.npz")

    xq_cov2d = cov_mask_2d(npz1["xq_cnt"], 120, 100)
    gb_cov2d = cov_mask_2d(npz1["gb_cnt"], 60, 150)
    em_cov2d = cov_mask_2d(npz2["em_cnt"], 60, 50)
    sc_cov2d = cov_mask_2d(npz2["sc_cnt"], 120, 30)

    out_path = cm.CACHE_DIR / f"f4_{tag}.parquet"
    writer = None; n_cols = 0
    max_yr = int(cutoff[:4])
    halves = sorted([(f"{yr}-01-01", f"{yr}-06-30") for yr in range(2021, max_yr + 1)] + [(f"{yr}-07-01", f"{yr}-12-31") for yr in range(2021, max_yr + 1)])

    for h_s, h_e in halves:
        udf = pd.read_parquet(univ_path, columns=["dt", "date_idx", "c6", "sw2_id"],
                              filters=[("dt", ">=", max(h_s, "2021-01-04")), ("dt", "<=", min(h_e, cutoff))]).reset_index(drop=True)
        if udf.empty: continue
        y_di = udf["date_idx"].to_numpy(dtype=np.int32) - d_start
        y_si = np.array([c6_to_s[c] for c in udf["c6"].to_numpy()], dtype=np.int32)
        y_sw2 = udf["sw2_id"].to_numpy(dtype=np.int16)

        xq_c = xq_cov2d[y_di, y_si]; gb_c = gb_cov2d[y_di, y_si]
        em_c = em_cov2d[y_di, y_si]; sc_c = sc_cov2d[y_di, y_si]

        def sl1(k, wins):
            cs = np.cumsum(npz1[k], axis=0, dtype=np.float64); r = slice_cs_yr(cs, wins, y_di, y_si); del cs; return r

        def sl2(k, wins):
            cs = np.cumsum(npz2[k], axis=0, dtype=np.float64); r = slice_cs_yr(cs, wins, y_di, y_si); del cs; return r

        out = {"dt": udf["dt"].to_numpy(), "c6": udf["c6"].to_numpy(),
               "f4_xq_cov_flag": xq_c.astype(np.float32), "f4_gb_cov_flag": gb_c.astype(np.float32)}
        n_idx = len(udf)
        del udf

        xqc = sl1("xq_cnt", (5, 20, 60))
        for w, v in xqc.items(): out[f"f4_xq_cnt_{w}d"] = np.where(xq_c, v, np.nan).astype(np.float32)
        out["f4_xq_accel_5v20"] = np.where(xq_c, xqc[5] * 4.0 - xqc[20], np.nan).astype(np.float32)
        out["f4_xq_accel_20v60"] = np.where(xq_c, xqc[20] * 3.0 - xqc[60], np.nan).astype(np.float32)
        out["f4_xq_burst_ratio_5v60"] = np.where(xq_c, xqc[5] / np.maximum(xqc[60] / 12.0, 0.1), np.nan).astype(np.float32)

        xqi = sl1("xq_inter", (5, 20, 60))
        for w, v in xqi.items(): out[f"f4_xq_inter_{w}d"] = np.where(xq_c, v, np.nan).astype(np.float32)
        out["f4_xq_inter_accel_5v20"] = np.where(xq_c, xqi[5] * 4.0 - xqi[20], np.nan).astype(np.float32)

        xql = sl1("xq_long", (60,))[60]; xqf = sl1("xq_fund", (60,))[60]
        xqp = sl1("xq_pos", (20, 60)); xqn = sl1("xq_neg", (20, 60))
        out["f4_xq_long_ratio_60d"] = np.where(xq_c, xql / np.maximum(xqc[60], 1.0), np.nan).astype(np.float32)
        out["f4_xq_fund_ratio_60d"] = np.where(xq_c, xqf / np.maximum(xqc[60], 1.0), np.nan).astype(np.float32)
        out["f4_xq_net_sent_20d"] = np.where(xq_c, (xqp[20] - xqn[20]) / np.maximum(xqc[20], 1.0), np.nan).astype(np.float32)
        out["f4_xq_net_sent_60d"] = np.where(xq_c, (xqp[60] - xqn[60]) / np.maximum(xqc[60], 1.0), np.nan).astype(np.float32)

        gbc = sl1("gb_cnt", (5, 20, 60))
        for w, v in gbc.items(): out[f"f4_gb_cnt_{w}d"] = np.where(gb_c, v, np.nan).astype(np.float32)
        out["f4_gb_accel_5v20"] = np.where(gb_c, gbc[5] * 4.0 - gbc[20], np.nan).astype(np.float32)
        out["f4_gb_accel_20v60"] = np.where(gb_c, gbc[20] * 3.0 - gbc[60], np.nan).astype(np.float32)
        out["f4_gb_burst_5v60"] = np.where(gb_c, gbc[5] / np.maximum(gbc[60] / 12.0, 0.5), np.nan).astype(np.float32)

        for w, v in sl1("gb_read", (5, 20, 60)).items(): out[f"f4_gb_read_{w}d"] = np.where(gb_c, v, np.nan).astype(np.float32)
        for w, v in sl1("gb_cmt", (20, 60)).items(): out[f"f4_gb_cmt_{w}d"] = np.where(gb_c, v, np.nan).astype(np.float32)
        gbfo = sl1("gb_fomo", (5, 20, 60)); gbpa = sl1("gb_panic", (5, 20, 60))
        out["f4_gb_fomo_ratio_5d"] = np.where(gb_c, gbfo[5] / np.maximum(gbc[5], 1.0), np.nan).astype(np.float32)
        out["f4_gb_fomo_ratio_20d"] = np.where(gb_c, gbfo[20] / np.maximum(gbc[20], 1.0), np.nan).astype(np.float32)
        out["f4_gb_panic_ratio_5d"] = np.where(gb_c, gbpa[5] / np.maximum(gbc[5], 1.0), np.nan).astype(np.float32)
        out["f4_gb_panic_ratio_20d"] = np.where(gb_c, gbpa[20] / np.maximum(gbc[20], 1.0), np.nan).astype(np.float32)
        out["f4_gb_fomo_minus_panic_20d"] = (out["f4_gb_fomo_ratio_20d"] - out["f4_gb_panic_ratio_20d"]).astype(np.float32)
        out["f4_gb_fomo_minus_panic_60d"] = np.where(gb_c, (gbfo[60] - gbpa[60]) / np.maximum(gbc[60], 1.0), np.nan).astype(np.float32)

        def rk_d(arr): return pd.DataFrame({"di": y_di, "v": arr}).groupby("di", sort=False)["v"].rank(pct=True).to_numpy(dtype=np.float32)
        out["f4_xq_inter_20d_rank"] = rk_d(out["f4_xq_inter_20d"])
        out["f4_gb_read_20d_rank"] = rk_d(out["f4_gb_read_20d"])
        out["f4_gb_cnt_20d_rank"] = rk_d(out["f4_gb_cnt_20d"])
        out["f4_div_xq_vs_guba_20d"] = (out["f4_xq_inter_20d_rank"] - out["f4_gb_read_20d_rank"]).astype(np.float32)
        out["f4_div_xq_cnt_vs_guba_20d"] = (rk_d(out["f4_xq_cnt_20d"]) - out["f4_gb_cnt_20d_rank"]).astype(np.float32)
        out["f4_div_xq_accel_vs_guba"] = (rk_d(out["f4_xq_accel_5v20"]) - rk_d(out["f4_gb_accel_5v20"])).astype(np.float32)
        out["f4_div_fund_vs_fomo"] = (rk_d(out["f4_xq_fund_ratio_60d"]) - rk_d(out["f4_gb_fomo_ratio_20d"])).astype(np.float32)

        for w, v in sl2("em_cnt", (5, 20, 60)).items(): out[f"f4_comm_em_cnt_{w}d"] = np.where(em_c, v, np.nan).astype(np.float32)
        for w, v in sl2("em_like", (5, 20, 60)).items(): out[f"f4_comm_em_like_{w}d"] = np.where(em_c, v, np.nan).astype(np.float32)
        for w, v in sl2("sc_cnt", (5, 20, 60)).items(): out[f"f4_comm_smart_cnt_{w}d"] = np.where(sc_c, v, np.nan).astype(np.float32)
        for w, v in sl2("sc_inter", (5, 20, 60)).items(): out[f"f4_comm_smart_inter_{w}d"] = np.where(sc_c, v, np.nan).astype(np.float32)
        out["f4_comm_smart_long_60d"] = np.where(sc_c, sl2("sc_long", (60,))[60], np.nan).astype(np.float32)

        fnc = sl2("fn_cnt", (1, 3, 5, 20, 60, 120))
        for w, v in fnc.items(): out[f"f4_fn_cnt_{w}d"] = v
        out["f4_fn_accel_5v20"] = fnc[5] * 4.0 - fnc[20]
        out["f4_fn_accel_20v60"] = fnc[20] * 3.0 - fnc[60]
        out["f4_fn_burst_3v60"] = fnc[3] / np.maximum(fnc[60] / 20.0, 0.1)
        out["f4_fn_first_buzz_5d"] = ((fnc[5] >= 2) & ((fnc[60] - fnc[5]) == 0)).astype(np.float32)

        fnp = sl2("fn_pos", (5, 20, 60)); fnn = sl2("fn_neg", (5, 20, 60))
        for w in (5, 20, 60):
            out[f"f4_fn_pos_{w}d"] = fnp[w]; out[f"f4_fn_neg_{w}d"] = fnn[w]; out[f"f4_fn_net_sent_{w}d"] = fnp[w] - fnn[w]
        out["f4_fn_pos_ratio_20d"] = (fnp[20] - fnn[20]) / np.maximum(fnc[20], 1.0)

        npc = sl2("np_cnt", (5, 20, 60))
        for w, v in npc.items(): out[f"f4_np_cnt_{w}d"] = v
        out["f4_np_net_sent_20d"] = sl2("np_pos", (20,))[20] - sl2("np_neg", (20,))[20]
        out["f4_media_tot_20d"] = fnc[20] + npc[20]
        out["f4_media_net_sent_20d"] = out["f4_fn_net_sent_20d"] + out["f4_np_net_sent_20d"]

        ok_sw2 = y_sw2 >= 0
        df_fn = pd.DataFrame({"di": y_di[ok_sw2], "sw2": y_sw2[ok_sw2], "fn20": fnc[20][ok_sw2], "fn_net": out["f4_fn_net_sent_20d"][ok_sw2]})
        r1 = np.full(n_idx, np.nan, dtype=np.float32); r1[ok_sw2] = df_fn.groupby(["di", "sw2"], sort=False)["fn20"].rank(pct=True).to_numpy(dtype=np.float32)
        r2 = np.full(n_idx, np.nan, dtype=np.float32); r2[ok_sw2] = df_fn.groupby(["di", "sw2"], sort=False)["fn20"].transform("mean").to_numpy(dtype=np.float32)
        r3 = np.full(n_idx, np.nan, dtype=np.float32); r3[ok_sw2] = df_fn.groupby(["di", "sw2"], sort=False)["fn_net"].transform("mean").to_numpy(dtype=np.float32)
        out["f4_fn_cnt_20d_ind_rank"] = r1
        out["f4_fn_ind_heat_20d"] = r2
        out["f4_fn_ind_net_sent_20d"] = r3
        out["f4_fn_cnt_20d_mkt_rank"] = rk_d(fnc[20])

        arrs = [pa.array(v if k in ("dt", "c6") else v.astype(np.float32)) for k, v in out.items()]
        cols_nm = list(out.keys())
        n_cols = len(cols_nm) - 2
        del out, df_fn
        tbl = pa.Table.from_arrays(arrs, names=cols_nm)
        del arrs
        if writer is None: writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    if writer: writer.close()
    (cm.CACHE_DIR / f"_tmp_f4_xqgb_{tag}.npz").unlink(missing_ok=True)
    (cm.CACHE_DIR / f"_tmp_f4_news_{tag}.npz").unlink(missing_ok=True)
    cm.check_mem_guard("Step3 F4 complete")
    print(f"[F4 Write] Saved {n_cols} factors to {out_path} in {time.time()-t0:.1f}s | RSS={cm.rss_mb()} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    tag = cm.tag_for_cutoff(args.cutoff)
    ctx = mp.get_context("spawn")
    for fn in (_worker_scan_xq_gb, _worker_scan_comm_news, _worker_write_f4):
        p = ctx.Process(target=fn, args=(args.cutoff, tag))
        p.start(); p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Step3 {fn.__name__} failed exitcode={p.exitcode}")


if __name__ == "__main__":
    main()
