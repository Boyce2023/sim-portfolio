#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 1 (Grid-to-Yearly-Parquet < 1.2 GB Peak RSS):
Build Family 1 (F1_IR_QA, 95 factors) & Family 2 (F2_NOTICES_REG, 90 factors).
Strictly PIT: pub_datetime_cst < T 09:20:00 -> avail_idx (Q8 #3).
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

RE_INST_SPLIT = re.compile(r"[；;、\n]+")
RE_INST_TOKEN = re.compile(r"(基金|证券|资管|资产|保险|投资|资本|银行|信托|财务|私募|研究|管理|人寿|养老|社保|Management|Capital|Partners|Asset|Fund|Bank|Securities|Group|Holdings)", re.I)
RE_HEADER_END = re.compile(r"(投资者提出的问题|主要内容介绍|问答环节|交流主要内容|一、)")

RE_FOREIGN = re.compile(r"摩根|高盛|瑞银|花旗|汇丰|野村|大和|美林|巴克莱|法巴|法兴|德银|淡马锡|贝莱德|富达|施罗德|安联|领航|先锋|威灵顿|Point72|Millennium|Citadel|Balyasny|Morgan|Goldman|UBS|JPMorgan|BlackRock|Fidelity|GIC|Temasek|Capital Group|Vanguard|QFII|外资|挪威|阿布扎比|新加坡政府", re.I)
RE_TOP_PUB = re.compile(r"易方达|嘉实|广发基金|富国基金|汇添富|南方基金|华夏基金|兴证全球|中欧基金|景顺长城|博时|招商基金|鹏华|银华|交银施罗德|睿远|泉果|朱雀|工银瑞信|华安基金")
RE_TOP_PRIV = re.compile(r"淡水泉|高毅|景林|重阳|敦和|幻方|九坤|明汸|灵均|千合|星石|保银|汐泰|聚鸣|仁桥|盘京|和谐汇一|东方港湾|正圆|源乐晟|彤源|宁泉|相聚")
RE_INSUR_SS = re.compile(r"社保|基本养老|中国人寿|国寿|平安资产|平安养老|太保|泰康|新华资产|太平资产|人保|大家资产|阳光资产|中再")
RE_TOP_BROK = re.compile(r"中信证券|中信建投|中金公司|华泰证券|国泰君安|海通证券|广发证券|招商证券|兴业证券|申万宏源|长江证券|天风证券|东吴证券|民生证券|开源证券|国盛证券|国金证券|浙商证券|方正证券")

IR_KW_SPECS = [
    ("optical", r"光模块|CPO|800G|1\.6T|光通信"),
    ("pcb", r"PCB|覆铜板|HDI|ABF"),
    ("compute", r"算力|GPU|服务器|数据中心|AIDC"),
    ("liquid", r"液冷|散热|浸没"),
    ("mlcc", r"MLCC|被动元件|电感|电容"),
    ("semi_eq", r"半导体设备|光刻|刻蚀|薄膜沉积|清洗设备"),
    ("semi_mem", r"存储芯片|HBM|DRAM|NAND|先进封装|CoWoS"),
    ("spec_gas", r"电子特气|光刻胶|湿电子化学品|靶材"),
    ("ai_model", r"大模型|人工智能|AIGC|AI应用|端侧AI"),
    ("robot", r"人形机器人|机器人|减速器|丝杠|灵巧手"),
    ("solid_bat", r"固态电池|半固态|钠离子电池|硅碳负极"),
    ("grid_es", r"储能|特高压|电网设备|变压器|HVDC"),
    ("aero_space", r"商业航天|低轨卫星|卫星互联网|火箭"),
    ("low_alt", r"低空经济|eVTOL|飞行汽车|无人机"),
    ("overseas", r"出海|海外订单|北美客户|海外建厂|欧洲市场|东南亚工厂"),
    ("price_hike", r"涨价|提价|调价|价格上涨|ASP提升"),
    ("full_cap", r"满产|产能利用率|供不应求|排产饱满|产能紧张"),
    ("expand", r"扩产|新增产能|项目投产|产能爬坡|一期投产"),
    ("orders", r"在手订单|订单饱满|中标|定点|大客户导入|量产交付"),
    ("prosperity", r"景气度|景气回升|需求回暖|下游复苏|拐点向上"),
    ("margin_up", r"毛利率提升|盈利能力改善|产品结构升级|降本增效"),
    ("guide_up", r"指引上调|业绩超预期|上修|订单增长"),
    ("dom_sub", r"国产替代|自主可控|去美化|卡脖子"),
    ("biomed", r"GLP-1|ADC|创新药|临床三期|FDA|出海授权"),
]
RE_IR_KWS = [(nm, re.compile(pat, re.I)) for nm, pat in IR_KW_SPECS]
HARDTECH_KWS = {"optical", "pcb", "compute", "liquid", "mlcc", "semi_eq", "semi_mem", "spec_gas", "ai_model", "robot", "solid_bat", "grid_es", "aero_space", "low_alt", "dom_sub", "biomed"}
PROSPERITY_KWS = {"overseas", "price_hike", "full_cap", "expand", "orders", "prosperity", "margin_up", "guide_up"}
RE_YOY_PCT = re.compile(r"(?:增长|上升|增加|提高|预增|扭亏).*?(\d+(?:\.\d+)?)%")


def slice_cs_year(cs: np.ndarray, windows: tuple[int, ...], y_di: np.ndarray, y_si: np.ndarray) -> dict[int, np.ndarray]:
    hi = cs[y_di, y_si]
    out = {}
    for w in windows:
        idx_lo = y_di - w
        v = idx_lo >= 0
        lo = np.zeros_like(hi)
        lo[v] = cs[idx_lo[v], y_si[v]]
        out[w] = (hi - lo).astype(np.float32)
    return out


def compute_days_since_grid(ev_2d: np.ndarray, cap: int = 250) -> np.ndarray:
    n_d, n_s = ev_2d.shape
    ds = np.full((n_d, n_s), cap, dtype=np.int16)
    last_d = np.full(n_s, -9999, dtype=np.int32)
    for d in range(n_d):
        hit = ev_2d[d] > 0
        last_d[hit] = d
        ds[d] = np.where(last_d >= 0, np.minimum(d - last_d, cap), cap).astype(np.int16)
    return ds


def fast_ind_rank_yr(y_di: np.ndarray, y_sw2: np.ndarray, vals: np.ndarray) -> np.ndarray:
    ok = y_sw2 >= 0
    s = pd.DataFrame({"di": y_di[ok], "sw2": y_sw2[ok], "v": vals[ok]}).groupby(["di", "sw2"], sort=False)["v"].rank(pct=True).to_numpy(dtype=np.float32)
    out = np.full(len(vals), np.nan, dtype=np.float32)
    out[ok] = s
    return out


def fast_ind_mean_yr(y_di: np.ndarray, y_sw2: np.ndarray, vals: np.ndarray) -> np.ndarray:
    ok = y_sw2 >= 0
    s = pd.DataFrame({"di": y_di[ok], "sw2": y_sw2[ok], "v": vals[ok]}).groupby(["di", "sw2"], sort=False)["v"].transform("mean").to_numpy(dtype=np.float32)
    out = np.full(len(vals), np.nan, dtype=np.float32)
    out[ok] = s
    return out


def fast_mkt_z_yr(y_di: np.ndarray, vals: np.ndarray) -> np.ndarray:
    df = pd.DataFrame({"di": y_di, "v": vals})
    g = df.groupby("di", sort=False)["v"]
    return ((df["v"] - g.transform("mean")) / g.transform("std").replace(0, 1.0)).fillna(0.0).to_numpy(dtype=np.float32)


def _run_f1_scan(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    univ21 = pd.read_parquet(cm.CACHE_DIR / f"univ_{tag}.parquet", columns=["c6"], filters=[("dt", ">=", "2021-01-04")])
    stocks = sorted(univ21["c6"].unique())
    del univ21
    c6_to_s = {c: i for i, c in enumerate(stocks)}
    n_d, n_s = len(cal_dates), len(stocks)
    d_start = int(np.searchsorted(cal_dates, "2020-07-01"))
    m_d = n_d - d_start

    def mk(dt=np.int16): return np.zeros((m_d, n_s), dtype=dt)
    grids = {
        "cnt": mk(), "textlen": mk(np.float32), "inst": mk(), "foreign": mk(), "pub": mk(),
        "priv": mk(), "insur": mk(), "brok": mk(), "mega20": mk(), "mega50": mk(), "spec": mk(), "perf": mk(),
    }
    for nm, _ in RE_IR_KWS:
        grids[f"kw_{nm}"] = mk()

    conn = cm.sqlite_ro(cm.DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    cur = conn.execute("SELECT sec_code, pub_datetime_cst, title, full_text, text_len FROM ir_qa WHERE substr(pub_datetime_cst,1,10)<=?", (cutoff,))
    batch = cur.fetchmany(5000)
    while batch:
        av = cm.map_pub_dt_to_avail_idx(np.array([r[1] or "" for r in batch], dtype=object), cal_dates)
        for i, r in enumerate(batch):
            d_i = int(av[i])
            if d_i < d_start or d_i >= n_d: continue
            s_i = c6_to_s.get(str(r[0]).zfill(6))
            if s_i is None: continue
            di = d_i - d_start
            title = str(r[2] or ""); txt = str(r[3] or "")
            grids["cnt"][di, s_i] += 1
            grids["textlen"][di, s_i] += np.log1p(max(0.0, float(r[4] or len(txt))))
            if "特定对象调研" in txt[:600] or "调研" in title: grids["spec"][di, s_i] += 1
            if "业绩说明会" in title or "业绩说明会" in txt[:400]: grids["perf"][di, s_i] += 1
            m_end = RE_HEADER_END.search(txt[:3500])
            hdr = txt[: m_end.start()] if m_end else txt[:2000]
            inst_n = sum(1 for p in RE_INST_SPLIT.split(hdr) if len(p.strip()) >= 4 and RE_INST_TOKEN.search(p))
            if inst_n == 0 and len(hdr) > 100: inst_n = 1
            grids["inst"][di, s_i] += min(inst_n, 300)
            if inst_n >= 20: grids["mega20"][di, s_i] += 1
            if inst_n >= 50: grids["mega50"][di, s_i] += 1
            for rx, gk in ((RE_FOREIGN, "foreign"), (RE_TOP_PUB, "pub"), (RE_TOP_PRIV, "priv"), (RE_INSUR_SS, "insur"), (RE_TOP_BROK, "brok")):
                hits = len(rx.findall(hdr))
                if hits: grids[gk][di, s_i] += min(hits, 20)
            full_s = title + "\n" + txt
            for nm, rx in RE_IR_KWS:
                if rx.search(full_s): grids[f"kw_{nm}"][di, s_i] += 1
        batch = cur.fetchmany(5000)
    conn.close()
    np.savez_compressed(cm.CACHE_DIR / f"_tmp_f1_grids_{tag}.npz", **grids)
    cm.check_mem_guard("F1 scan & npz")
    print(f"[F1 Scan] Saved compressed grids in {time.time()-t0:.1f}s | RSS={cm.rss_mb()} MB", flush=True)


def _run_f1_write(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    d_start = int(np.searchsorted(cal_dates, "2020-07-01"))
    # Read univ21 year-by-year + split H1/H2, build pa.Table.from_arrays directly (zero pd.DataFrame copy -> Peak RSS < 950 MB!)
    univ_path = cm.CACHE_DIR / f"univ_{tag}.parquet"
    npz = np.load(cm.CACHE_DIR / f"_tmp_f1_grids_{tag}.npz")
    ds_last_grid = compute_days_since_grid(npz["cnt"], 250)

    cal_all_stocks = set()
    pf_u = pq.ParquetFile(univ_path)
    for b in pf_u.iter_batches(batch_size=500_000, columns=["dt", "c6"]):
        bdf = b.to_pandas()
        sub = bdf[bdf["dt"] >= "2021-01-04"]
        if not sub.empty:
            cal_all_stocks.update(sub["c6"].unique())
    stocks = sorted(cal_all_stocks)
    c6_to_s = {c: i for i, c in enumerate(stocks)}

    out_path = cm.CACHE_DIR / f"f1_{tag}.parquet"
    writer = None
    n_cols = 0
    max_yr = int(cutoff[:4])
    halves = [(f"{yr}-01-01", f"{yr}-06-30") for yr in range(2021, max_yr + 1)] + [(f"{yr}-07-01", f"{yr}-12-31") for yr in range(2021, max_yr + 1)]
    halves.sort()

    for h_s, h_e in halves:
        udf = pd.read_parquet(univ_path, columns=["dt", "date_idx", "c6", "sw2_id", "mcap_yi_t1"],
                              filters=[("dt", ">=", max(h_s, "2021-01-04")), ("dt", "<=", min(h_e, cutoff))]).reset_index(drop=True)
        if udf.empty:
            continue
        y_di = udf["date_idx"].to_numpy(dtype=np.int32) - d_start
        y_si = np.array([c6_to_s[c] for c in udf["c6"].to_numpy()], dtype=np.int32)
        y_sw2 = udf["sw2_id"].to_numpy(dtype=np.int16)
        y_mc = np.maximum(udf["mcap_yi_t1"].to_numpy(dtype=np.float32), 1.0)
        n_y = len(udf)
        out = {"dt": udf["dt"].to_numpy(), "c6": udf["c6"].to_numpy()}
        del udf

        def sl(k, wins):
            cs = np.cumsum(npz[k], axis=0, dtype=np.float64)
            res = slice_cs_year(cs, wins, y_di, y_si)
            del cs
            return res

        cw = sl("cnt", (5, 10, 20, 60, 120))
        for w, v in cw.items(): out[f"f1_ir_cnt_{w}d"] = v
        tw = sl("textlen", (20, 60, 120))
        for w, v in tw.items(): out[f"f1_ir_textlen_{w}d"] = v
        out["f1_ir_avg_len_60d"] = (tw[60] / np.maximum(cw[60], 1.0)) * (cw[60] > 0)

        iw = sl("inst", (5, 10, 20, 60, 120))
        for w, v in iw.items(): out[f"f1_ir_inst_cnt_{w}d"] = v
        out["f1_ir_inst_per_evt_60d"] = (iw[60] / np.maximum(cw[60], 1.0)) * (cw[60] > 0)

        mw = sl("mega20", (20, 60, 120))
        for w, v in mw.items(): out[f"f1_ir_mega20_cnt_{w}d"] = v
        out["f1_ir_mega50_cnt_60d"] = sl("mega50", (60,))[60]

        out["f1_ir_accel_5v20"] = cw[5] * 4.0 - cw[20]
        out["f1_ir_accel_20v60"] = cw[20] * 3.0 - cw[60]
        out["f1_ir_inst_accel_20v60"] = iw[20] * 3.0 - iw[60]
        out["f1_ir_breakout_first_20d"] = ((cw[20] >= 2) & ((cw[120] - cw[20]) == 0)).astype(np.float32)
        out["f1_ir_days_since_last"] = ds_last_grid[y_di, y_si].astype(np.float32)

        out["f1_ir_cnt_20d_ind_rank"] = fast_ind_rank_yr(y_di, y_sw2, cw[20])
        out["f1_ir_cnt_60d_ind_rank"] = fast_ind_rank_yr(y_di, y_sw2, cw[60])
        out["f1_ir_inst_60d_ind_rank"] = fast_ind_rank_yr(y_di, y_sw2, iw[60])
        out["f1_ir_breadth_in_sw2_20d"] = fast_ind_mean_yr(y_di, y_sw2, (cw[20] > 0).astype(np.float32))
        out["f1_ir_cnt_60d_z"] = fast_mkt_z_yr(y_di, cw[60])
        out["f1_ir_inst_60d_z"] = fast_mkt_z_yr(y_di, iw[60])
        out["f1_ir_inst_density_vs_mcap_60d"] = (np.log1p(iw[60]) / np.log1p(y_mc)).astype(np.float32)

        i60 = iw[60]; m20_60 = mw[60]
        fw = sl("foreign", (20, 60, 120))
        for w, v in fw.items(): out[f"f1_ir_foreign_{w}d"] = v
        out["f1_ir_foreign_ratio_60d"] = fw[60] / np.maximum(i60, 1.0)
        out["f1_ir_foreign_new_20d"] = ((fw[20] > 0) & ((fw[120] - fw[20]) == 0)).astype(np.float32)
        f60 = fw[60]

        pw = sl("pub", (20, 60, 120))
        for w, v in pw.items(): out[f"f1_ir_top_pub_{w}d"] = v
        out["f1_ir_top_pub_ratio_60d"] = pw[60] / np.maximum(i60, 1.0)
        prw = sl("priv", (20, 60, 120))
        for w, v in prw.items(): out[f"f1_ir_top_priv_{w}d"] = v
        out["f1_ir_top_priv_ratio_60d"] = prw[60] / np.maximum(i60, 1.0)
        inw = sl("insur", (20, 60, 120))
        for w, v in inw.items(): out[f"f1_ir_insur_ss_{w}d"] = v
        brw = sl("brok", (20, 60, 120))
        for w, v in brw.items(): out[f"f1_ir_top_brok_{w}d"] = v

        out["f1_ir_buyside_purity_60d"] = (f60 + pw[60] + prw[60] + inw[60]) / np.maximum(i60, 1.0)
        out["f1_ir_foreign_pub_sync_60d"] = np.minimum(f60, pw[60])
        out["f1_ir_spec_vs_perf_60d"] = sl("spec", (60,))[60] - sl("perf", (60,))[60]

        # n_y is already defined above; delete redundant n_y = len(idx) line if present
        ht20 = np.zeros(n_y, dtype=np.float32); ht60 = np.zeros(n_y, dtype=np.float32); ht120 = np.zeros(n_y, dtype=np.float32)
        pr20 = np.zeros(n_y, dtype=np.float32); pr60 = np.zeros(n_y, dtype=np.float32); pr120 = np.zeros(n_y, dtype=np.float32)
        div60 = np.zeros(n_y, dtype=np.float32)
        for nm, _ in RE_IR_KWS:
            kw = sl(f"kw_{nm}", (20, 60, 120))
            out[f"f1_ir_kw_{nm}_60d"] = kw[60]
            div60 += (kw[60] > 0)
            if nm in HARDTECH_KWS: ht20 += (kw[20] > 0); ht60 += (kw[60] > 0); ht120 += (kw[120] > 0)
            if nm in PROSPERITY_KWS: pr20 += (kw[20] > 0); pr60 += (kw[60] > 0); pr120 += (kw[120] > 0)
            if nm == "price_hike": out["f1_ir_pricehike_first_inflect_20d"] = ((kw[20] > 0) & ((kw[120] - kw[20]) == 0)).astype(np.float32)
            elif nm == "full_cap": out["f1_ir_fullcap_first_inflect_20d"] = ((kw[20] > 0) & ((kw[120] - kw[20]) == 0)).astype(np.float32)
            elif nm == "orders": out["f1_ir_orders_accel_20v60"] = kw[20] * 3.0 - kw[60]
            elif nm == "overseas": out["f1_ir_overseas_score_20d"] = kw[20]; out["f1_ir_overseas_score_60d"] = kw[60]

        out["f1_ir_hardtech_score_20d"] = ht20; out["f1_ir_hardtech_score_60d"] = ht60; out["f1_ir_hardtech_score_120d"] = ht120
        out["f1_ir_prosperity_score_20d"] = pr20; out["f1_ir_prosperity_score_60d"] = pr60; out["f1_ir_prosperity_score_120d"] = pr120
        out["f1_ir_hardtech_first_inflect_20d"] = ((ht20 > 0) & ((ht120 - ht20) == 0)).astype(np.float32)
        out["f1_ir_kw_diversity_60d"] = div60
        out["f1_ir_hardtech_ind_rank_60d"] = fast_ind_rank_yr(y_di, y_sw2, ht60)
        out["f1_ir_prosperity_ind_rank_60d"] = fast_ind_rank_yr(y_di, y_sw2, pr60)
        out["f1_ir_mega_x_prosperity_60d"] = (np.log1p(m20_60) * pr60).astype(np.float32)
        out["f1_ir_foreign_x_hardtech_60d"] = (np.log1p(f60) * ht60).astype(np.float32)

        arrs = [pa.array(v if k in ("dt", "c6") else v.astype(np.float32)) for k, v in out.items()]
        cols_nm = list(out.keys())
        n_cols = len(cols_nm) - 2
        del out
        tbl = pa.Table.from_arrays(arrs, names=cols_nm)
        del arrs
        if writer is None: writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    if writer: writer.close()
    (cm.CACHE_DIR / f"_tmp_f1_grids_{tag}.npz").unlink(missing_ok=True)
    cm.check_mem_guard("Step1 F1 write complete")
    print(f"[F1 Write] Saved {n_cols} factors to {out_path} in {time.time()-t0:.1f}s | RSS={cm.rss_mb()} MB", flush=True)


def _run_f2_scan(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    univ21 = pd.read_parquet(cm.CACHE_DIR / f"univ_{tag}.parquet", columns=["c6"], filters=[("dt", ">=", "2021-01-04")])
    stocks = sorted(univ21["c6"].unique())
    del univ21
    c6_to_s = {c: i for i, c in enumerate(stocks)}
    n_d, n_s = len(cal_dates), len(stocks)
    d_start = int(np.searchsorted(cal_dates, "2020-01-02"))
    m_d = n_d - d_start

    def mk(dt=np.int16): return np.zeros((m_d, n_s), dtype=dt)
    g_names = [
        "pp_pos", "pp_strong", "pp_turn", "pp_neg", "pp_up_rev", "pp_dn_rev",
        "tox", "inv", "inq", "rep", "warn", "law", "delist",
        "contract", "buyback", "buyback_can", "ins_buy", "incent", "capex", "ma", "div", "rd",
        "reduce", "unlock", "pledge", "not_tot",
    ]
    grids = {nm: mk() for nm in g_names}
    grids["pp_score"] = mk(np.float32)
    grids["pp_yoy"] = mk(np.float32)

    conn = cm.sqlite_ro(cm.DATA_DIR / "cninfo_notices_5y_pit.db")
    cur = conn.execute("SELECT sec_code, pub_datetime_cst, title, ann_type FROM notices WHERE substr(pub_datetime_cst,1,10)<=?", (cutoff,))
    batch = cur.fetchmany(20000)
    while batch:
        av = cm.map_pub_dt_to_avail_idx(np.array([r[1] or "" for r in batch], dtype=object), cal_dates)
        for i, r in enumerate(batch):
            d_i = int(av[i])
            if d_i < d_start or d_i >= n_d: continue
            s_i = c6_to_s.get(str(r[0]).zfill(6))
            if s_i is None: continue
            di = d_i - d_start
            title = str(r[2] or ""); at = str(r[3] or "")
            grids["not_tot"][di, s_i] += 1
            if "业绩预告" in at or "业绩预告" in title or "业绩快报" in title:
                is_rev = "修正" in title
                if "扭亏" in at or "扭亏" in title:
                    grids["pp_pos"][di, s_i] += 1; grids["pp_strong"][di, s_i] += 1; grids["pp_turn"][di, s_i] += 1; grids["pp_score"][di, s_i] += 2.0
                    if is_rev: grids["pp_up_rev"][di, s_i] += 1
                elif "预增" in at or "预增" in title or "大幅上升" in title:
                    grids["pp_pos"][di, s_i] += 1; grids["pp_strong"][di, s_i] += 1; grids["pp_score"][di, s_i] += 1.5
                    if is_rev: grids["pp_up_rev"][di, s_i] += 1
                elif "略增" in at or "略增" in title or "续盈" in at:
                    grids["pp_pos"][di, s_i] += 1; grids["pp_score"][di, s_i] += 1.0
                    if is_rev: grids["pp_up_rev"][di, s_i] += 1
                elif "减亏" in at or "减亏" in title:
                    grids["pp_pos"][di, s_i] += 1; grids["pp_score"][di, s_i] += 0.5
                elif "首亏" in at or "增亏" in at or "续亏" in at or "预亏" in title:
                    grids["pp_neg"][di, s_i] += 1; grids["pp_score"][di, s_i] -= 2.0
                    if is_rev: grids["pp_dn_rev"][di, s_i] += 1
                elif "预减" in at or "预减" in title or "略减" in at or "下滑" in title:
                    grids["pp_neg"][di, s_i] += 1; grids["pp_score"][di, s_i] -= 1.2
                    if is_rev: grids["pp_dn_rev"][di, s_i] += 1
                m_pct = RE_YOY_PCT.search(title)
                if m_pct: grids["pp_yoy"][di, s_i] = max(grids["pp_yoy"][di, s_i], min(float(m_pct.group(1)), 1000.0))

            if "立案" in title or "行政处罚" in title: grids["tox"][di, s_i] += 1; grids["inv"][di, s_i] += 1
            elif "问询函" in title or "关注函" in title or "问询函" in at:
                if "回复" in title or "回复" in at: grids["rep"][di, s_i] += 1
                else: grids["tox"][di, s_i] += 1; grids["inq"][di, s_i] += 1
            elif "监管函" in title or "警示函" in title or "通报批评" in title: grids["tox"][di, s_i] += 1; grids["warn"][di, s_i] += 1
            elif "诉讼" in title or "仲裁" in title or "违规担保" in title: grids["tox"][di, s_i] += 1; grids["law"][di, s_i] += 1
            elif "退市风险" in title or "终止上市" in title: grids["tox"][di, s_i] += 1; grids["delist"][di, s_i] += 1

            if any(k in title for k in ("中标", "重大合同", "日常经营合同", "战略合作", "定点通知", "采购合同")): grids["contract"][di, s_i] += 1
            if "回购" in title or "回购" in at:
                grids["buyback"][di, s_i] += 1
                if "注销" in title: grids["buyback_can"][di, s_i] += 1
            if ("增持" in title or "增持" in at) and "减持" not in title: grids["ins_buy"][di, s_i] += 1
            if any(k in title or k in at for k in ("股权激励", "限制性股票", "股票期权", "员工持股")): grids["incent"][di, s_i] += 1
            if any(k in title for k in ("投产", "扩产", "建设", "募投", "向特定对象发行", "定增", "可转债")): grids["capex"][di, s_i] += 1
            if any(k in title or k in at for k in ("并购", "重大资产重组", "收购", "购买资产")): grids["ma"][di, s_i] += 1
            if any(k in title or k in at for k in ("权益分派", "分配预案", "利润分配", "现金分红")): grids["div"][di, s_i] += 1
            if any(k in title for k in ("药品注册", "临床试验", "获批", "批件", "发明专利", "中试")): grids["rd"][di, s_i] += 1
            if "减持" in title or "减持" in at: grids["reduce"][di, s_i] += 1
            if any(k in title or k in at for k in ("限售", "解禁", "上市流通")): grids["unlock"][di, s_i] += 1
            if "质押" in title or "质押" in at or "冻结" in title: grids["pledge"][di, s_i] += 1
        batch = cur.fetchmany(20000)
    conn.close()

    rt = pd.read_parquet(cm.DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet")
    rt["pub_dt"] = rt["pub_datetime_cst"].astype(str)
    rt = rt[rt["pub_dt"].str.slice(0, 10) <= cutoff]
    if not rt.empty:
        av_rt = cm.map_pub_dt_to_avail_idx(rt["pub_dt"].to_numpy(), cal_dates)
        rt_tox = mk(); rt_inv = mk(); rt_inq = mk(); rt_warn = mk(); rt_law = mk(); rt_del = mk()
        for i, r in enumerate(rt.itertuples(index=False)):
            d_i = int(av_rt[i])
            if d_i < d_start or d_i >= n_d: continue
            s_i = c6_to_s.get(str(r.sec_code).zfill(6))
            if s_i is None: continue
            di = d_i - d_start; t = str(r.title or "")
            if "回复" in t and ("问询" in t or "关注" in t):
                grids["rep"][di, s_i] = max(grids["rep"][di, s_i], 1); continue
            rt_tox[di, s_i] += 1
            if "立案" in t or "处罚" in t: rt_inv[di, s_i] += 1
            elif "问询" in t or "关注" in t: rt_inq[di, s_i] += 1
            elif "监管" in t or "警示" in t or "批评" in t: rt_warn[di, s_i] += 1
            elif "诉讼" in t or "仲裁" in t or "冻结" in t: rt_law[di, s_i] += 1
            elif "退市" in t or "终止" in t: rt_del[di, s_i] += 1
        grids["tox"] = np.maximum(grids["tox"], rt_tox); grids["inv"] = np.maximum(grids["inv"], rt_inv)
        grids["inq"] = np.maximum(grids["inq"], rt_inq); grids["warn"] = np.maximum(grids["warn"], rt_warn)
        grids["law"] = np.maximum(grids["law"], rt_law); grids["delist"] = np.maximum(grids["delist"], rt_del)
        del rt_tox, rt_inv, rt_inq, rt_warn, rt_law, rt_del
    del rt

    np.savez_compressed(cm.CACHE_DIR / f"_tmp_f2_grids_{tag}.npz", **grids)
    cm.check_mem_guard("F2 scan & npz")
    print(f"[F2 Scan] Saved compressed grids in {time.time()-t0:.1f}s | RSS={cm.rss_mb()} MB", flush=True)


def _run_f2_write(cutoff: str, tag: str) -> None:
    t0 = time.time()
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    d_start = int(np.searchsorted(cal_dates, "2020-01-02"))
    univ_path = cm.CACHE_DIR / f"univ_{tag}.parquet"

    cal_all_stocks = set()
    for b in pq.ParquetFile(univ_path).iter_batches(batch_size=500_000, columns=["dt", "c6"]):
        bdf = b.to_pandas()
        sub = bdf[bdf["dt"] >= "2021-01-04"]
        if not sub.empty: cal_all_stocks.update(sub["c6"].unique())
    stocks = sorted(cal_all_stocks)
    c6_to_s = {c: i for i, c in enumerate(stocks)}

    npz = np.load(cm.CACHE_DIR / f"_tmp_f2_grids_{tag}.npz")
    ds_pp_pos = compute_days_since_grid(npz["pp_pos"], 250)
    ds_pp_neg = compute_days_since_grid(npz["pp_neg"], 250)
    ds_tox = compute_days_since_grid(npz["tox"], 250)

    out_path = cm.CACHE_DIR / f"f2_{tag}.parquet"
    writer = None
    n_cols = 0
    max_yr = int(cutoff[:4])
    halves = sorted([(f"{yr}-01-01", f"{yr}-06-30") for yr in range(2021, max_yr + 1)] + [(f"{yr}-07-01", f"{yr}-12-31") for yr in range(2021, max_yr + 1)])

    for h_s, h_e in halves:
        udf = pd.read_parquet(univ_path, columns=["dt", "date_idx", "c6", "sw2_id"],
                              filters=[("dt", ">=", max(h_s, "2021-01-04")), ("dt", "<=", min(h_e, cutoff))]).reset_index(drop=True)
        if udf.empty: continue
        y_di = udf["date_idx"].to_numpy(dtype=np.int32) - d_start
        y_si = np.array([c6_to_s[c] for c in udf["c6"].to_numpy()], dtype=np.int32)
        y_sw2 = udf["sw2_id"].to_numpy(dtype=np.int16)
        out = {"dt": udf["dt"].to_numpy(), "c6": udf["c6"].to_numpy()}
        del udf

        def sl(k, wins):
            cs = np.cumsum(npz[k], axis=0, dtype=np.float64)
            res = slice_cs_year(cs, wins, y_di, y_si)
            del cs
            return res

        for w, v in sl("pp_pos", (5, 10, 20, 60, 120, 250)).items(): out[f"f2_pp_pos_{w}d"] = v
        for w, v in sl("pp_strong", (5, 10, 20, 60, 120)).items(): out[f"f2_pp_strong_{w}d"] = v
        for w, v in sl("pp_turn", (20, 60, 120, 250)).items(): out[f"f2_pp_turn_{w}d"] = v
        for w, v in sl("pp_neg", (10, 20, 60, 120, 250)).items(): out[f"f2_pp_neg_{w}d"] = v
        for w, v in sl("pp_score", (20, 60, 120, 250)).items(): out[f"f2_pp_net_score_{w}d"] = v
        out["f2_pp_days_since_pos"] = ds_pp_pos[y_di, y_si].astype(np.float32)
        out["f2_pp_days_since_neg"] = ds_pp_neg[y_di, y_si].astype(np.float32)
        for w, v in sl("pp_up_rev", (60, 120)).items(): out[f"f2_pp_upward_rev_{w}d"] = v
        out["f2_pp_downward_rev_60d"] = sl("pp_dn_rev", (60,))[60]
        out["f2_pp_yoy_pct_60d"] = sl("pp_yoy", (60,))[60]
        out["f2_pp_consec_pos_1y"] = (out["f2_pp_pos_250d"] >= 2).astype(np.float32)
        out["f2_pp_ind_pos_ratio_20d"] = fast_ind_mean_yr(y_di, y_sw2, (out["f2_pp_pos_20d"] > 0).astype(np.float32))
        out["f2_pp_ind_net_score_60d"] = fast_ind_mean_yr(y_di, y_sw2, out["f2_pp_net_score_60d"])

        for w, v in sl("tox", (5, 10, 20, 60, 120, 250)).items(): out[f"f2_reg_tox_{w}d"] = v
        out["f2_reg_days_since_tox"] = ds_tox[y_di, y_si].astype(np.float32)
        out["f2_reg_clean_1y_flag"] = (out["f2_reg_tox_250d"] == 0).astype(np.float32)
        for w, v in sl("inv", (20, 60, 120, 250)).items(): out[f"f2_reg_investigate_{w}d"] = v
        for w, v in sl("inq", (20, 60, 120)).items(): out[f"f2_reg_inquiry_{w}d"] = v
        for w, v in sl("rep", (20, 60)).items(): out[f"f2_reg_inquiry_reply_{w}d"] = v
        out["f2_reg_unreplied_risk_60d"] = np.maximum(0.0, out["f2_reg_inquiry_60d"] - out["f2_reg_inquiry_reply_60d"]).astype(np.float32)
        for w, v in sl("warn", (20, 60, 120)).items(): out[f"f2_reg_warning_{w}d"] = v
        for w, v in sl("law", (60, 120, 250)).items(): out[f"f2_reg_lawsuit_{w}d"] = v
        for w, v in sl("delist", (60, 120)).items(): out[f"f2_reg_delist_warn_{w}d"] = v
        out["f2_reg_tox_ind_rank_60d"] = fast_ind_rank_yr(y_di, y_sw2, out["f2_reg_tox_60d"])

        for w, v in sl("contract", (10, 20, 60, 120)).items(): out[f"f2_not_contract_{w}d"] = v
        for w, v in sl("buyback", (20, 60, 120)).items(): out[f"f2_not_buyback_{w}d"] = v
        out["f2_not_buyback_cancel_120d"] = sl("buyback_can", (120,))[120]
        for w, v in sl("ins_buy", (20, 60)).items(): out[f"f2_not_insider_buy_{w}d"] = v
        for w, v in sl("incent", (20, 60, 120)).items(): out[f"f2_not_incentive_{w}d"] = v
        for w, v in sl("capex", (20, 60)).items(): out[f"f2_not_capex_{w}d"] = v
        for w, v in sl("ma", (20, 60)).items(): out[f"f2_not_ma_{w}d"] = v
        for w, v in sl("div", (60, 250)).items(): out[f"f2_not_dividend_{w}d"] = v
        for w, v in sl("rd", (20, 60)).items(): out[f"f2_not_rd_approve_{w}d"] = v
        for w, v in sl("reduce", (10, 20, 60)).items(): out[f"f2_not_reduce_{w}d"] = v
        for w, v in sl("unlock", (10, 20)).items(): out[f"f2_not_unlock_{w}d"] = v
        for w, v in sl("pledge", (20, 60)).items(): out[f"f2_not_pledge_{w}d"] = v
        for w, v in sl("not_tot", (20, 60)).items(): out[f"f2_not_total_cnt_{w}d"] = v

        pos60 = out["f2_not_contract_60d"] + out["f2_not_buyback_60d"] + out["f2_not_insider_buy_60d"] + out["f2_not_incentive_60d"] + out["f2_not_capex_60d"] + out["f2_not_rd_approve_60d"]
        neg60 = out["f2_not_reduce_60d"] + out["f2_not_unlock_20d"] + out["f2_not_pledge_60d"] + out["f2_reg_tox_60d"]
        out["f2_not_net_cat_20d"] = (out["f2_not_contract_20d"] + out["f2_not_buyback_20d"] + out["f2_not_insider_buy_20d"] + out["f2_not_incentive_20d"] - out["f2_not_reduce_20d"] - out["f2_not_unlock_20d"] - out["f2_reg_tox_20d"]).astype(np.float32)
        out["f2_not_net_cat_60d"] = (pos60 - neg60).astype(np.float32)
        out["f2_not_insider_net_60d"] = (out["f2_not_insider_buy_60d"] + out["f2_not_buyback_60d"] - out["f2_not_reduce_60d"]).astype(np.float32)
        out["f2_not_net_cat_ind_rank_60d"] = fast_ind_rank_yr(y_di, y_sw2, out["f2_not_net_cat_60d"])

        arrs = [pa.array(v if k in ("dt", "c6") else v.astype(np.float32)) for k, v in out.items()]
        cols_nm = list(out.keys())
        n_cols = len(cols_nm) - 2
        del out
        tbl = pa.Table.from_arrays(arrs, names=cols_nm)
        del arrs
        if writer is None: writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
        writer.write_table(tbl)
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    if writer: writer.close()
    (cm.CACHE_DIR / f"_tmp_f2_grids_{tag}.npz").unlink(missing_ok=True)
    cm.check_mem_guard("Step1 F2 write complete")
    print(f"[F2 Write] Saved {n_cols} factors to {out_path} in {time.time()-t0:.1f}s | RSS={cm.rss_mb()} MB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    tag = cm.tag_for_cutoff(args.cutoff)
    ctx = mp.get_context("spawn")
    for fn in (_run_f1_scan, _run_f1_write, _run_f2_scan, _run_f2_write):
        p = ctx.Process(target=fn, args=(args.cutoff, tag))
        p.start(); p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Step1 {fn.__name__} failed exitcode={p.exitcode}")


if __name__ == "__main__":
    main()
