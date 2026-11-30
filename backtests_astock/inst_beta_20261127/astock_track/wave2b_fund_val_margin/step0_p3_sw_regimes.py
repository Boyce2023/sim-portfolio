#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_p3_sw_regimes.py: Pass 3 - SW2021+SW2014 PIT industries, beta_regimes, CSI300 & LargeEW benchmarks."""
from __future__ import annotations
import os, sys, gc, json, time, argparse, warnings
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import ROOT, PATCH, check_mem

REG2_PATH = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track/beta_regimes_2015_2026_pit.parquet"
IDX_PATH = f"{ROOT}/output/csrc_policy_100factors_20261114/national_team/v3_cache/indices_to_20261124.parquet"
ETF_PATH = f"{ROOT}/sim-portfolio/backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet"

SW2014_P4 = {
    "1104": ("农林牧渔", "养殖业"), "1105": ("农林牧渔", "农业综合Ⅱ"), "1106": ("农林牧渔", "渔业"), "1107": ("农林牧渔", "种植业"),
    "2101": ("石油石化", "油气开采Ⅱ"), "2102": ("煤炭", "煤炭开采"), "2103": ("钢铁", "普钢"), "2104": ("石油石化", "油服工程"),
    "2201": ("石油石化", "炼化及贸易"), "2203": ("基础化工", "化学制品"), "2204": ("基础化工", "化学纤维"), "2205": ("基础化工", "塑料"),
    "2206": ("基础化工", "橡胶"), "2207": ("基础化工", "化学原料"), "2301": ("钢铁", "普钢"), "2302": ("钢铁", "特钢Ⅱ"),
    "2401": ("有色金属", "工业金属"), "2402": ("基础化工", "非金属材料Ⅱ"), "2405": ("有色金属", "小金属"),
    "2501": ("建筑材料", "水泥"), "2502": ("建筑装饰", "专业工程"), "2601": ("机械设备", "通用设备"), "2602": ("机械设备", "专用设备"),
    "2603": ("机械设备", "轨交设备Ⅱ"), "2604": ("电力设备", "电网设备"), "2605": ("机械设备", "工程机械"),
    "2701": ("电子", "半导体"), "2702": ("电子", "元件"), "2705": ("电子", "消费电子"), "2801": ("汽车", "乘用车"),
    "2802": ("汽车", "汽车零部件"), "2803": ("汽车", "汽车服务"), "3101": ("汽车", "商用车"), "3102": ("汽车", "汽车零部件"),
    "3103": ("国防军工", "航空装备Ⅱ"), "3104": ("汽车", "摩托车及其他"), "3201": ("通信", "通信设备"), "3202": ("计算机", "软件开发"),
    "3301": ("家用电器", "白色家电"), "3401": ("食品饮料", "白酒Ⅱ"), "3402": ("食品饮料", "饮料乳品"),
    "3403": ("食品饮料", "食品加工"), "3404": ("食品饮料", "调味发酵品Ⅱ"), "3501": ("纺织服饰", "纺织制造"), "3502": ("纺织服饰", "服装家纺"),
    "3601": ("轻工制造", "造纸"), "3602": ("轻工制造", "包装印刷"), "3603": ("轻工制造", "家居用品"), "3604": ("社会服务", "专业服务"),
    "3701": ("医药生物", "化学制药"), "3703": ("医药生物", "中药Ⅱ"), "3704": ("医药生物", "生物制品"),
    "3705": ("医药生物", "医疗器械"), "3706": ("医药生物", "医疗服务"), "4101": ("公用事业", "电力"),
    "4102": ("环保", "环境治理"), "4104": ("环保", "环保设备Ⅱ"), "4201": ("交通运输", "铁路公路"), "4202": ("交通运输", "航运港口"),
    "4203": ("交通运输", "航空机场"), "4204": ("交通运输", "航运港口"), "4205": ("交通运输", "物流"), "4206": ("交通运输", "铁路公路"),
    "4207": ("交通运输", "航空机场"), "4208": ("交通运输", "物流"), "4302": ("房地产", "房地产开发"),
    "4401": ("银行", "股份制银行Ⅱ"), "4402": ("非银金融", "保险Ⅱ"), "4403": ("非银金融", "证券Ⅱ"), "4404": ("非银金融", "多元金融"),
    "4501": ("商贸零售", "一般零售"), "4505": ("商贸零售", "贸易Ⅱ"), "4601": ("社会服务", "酒店餐饮"),
    "4602": ("社会服务", "旅游及景区"), "4603": ("社会服务", "专业服务"), "4604": ("社会服务", "教育"), "4605": ("社会服务", "专业服务"),
    "4701": ("通信", "通信服务"), "4702": ("传媒", "影视院线"), "4703": ("计算机", "IT服务Ⅱ"), "4704": ("传媒", "广告营销"),
    "4801": ("银行", "股份制银行Ⅱ"), "4903": ("非银金融", "证券Ⅱ"), "6203": ("建筑装饰", "装修装饰Ⅱ"), "6205": ("建筑装饰", "基础建设"),
    "6302": ("电力设备", "电机Ⅱ"), "6303": ("电力设备", "光伏设备"), "6304": ("电力设备", "电池"),
    "6401": ("机械设备", "通用设备"), "6402": ("机械设备", "专用设备"), "6403": ("机械设备", "自动化设备"), "6404": ("机械设备", "工程机械"),
    "7101": ("计算机", "计算机设备"), "7102": ("计算机", "软件开发"), "7201": ("传媒", "出版"), "7202": ("传媒", "游戏Ⅱ"),
    "7203": ("传媒", "影视院线"), "7301": ("通信", "通信服务"), "7302": ("通信", "通信设备"),
}
SW_P2 = {"11": "农林牧渔", "22": "基础化工", "23": "钢铁", "24": "有色金属", "27": "电子", "28": "汽车", "33": "家用电器",
         "34": "食品饮料", "35": "纺织服饰", "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
         "43": "房地产", "45": "商贸零售", "46": "社会服务", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
         "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工", "71": "计算机", "72": "传媒",
         "73": "通信", "74": "煤炭", "75": "石油石化", "76": "环保", "77": "美容护理"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", required=True)
    args = ap.parse_args()
    t0, mdir, rdir, cutoff = time.time(), args.mmap_dir, f"{args.mmap_dir}/raw", args.cutoff

    dates = np.load(f"{rdir}/dates.npy")
    codes = np.load(f"{rdir}/codes.npy")
    T, N = len(dates), len(codes)
    c6_j = {str(c): j for j, c in enumerate(codes)}

    sw = pd.read_parquet(f"{PATCH}/sw_2021_pit_clean.parquet")
    sw = sw[sw["start_date"] <= cutoff].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6); sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1, s2, s3, icl = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["sw3"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1[i]) or not s1[i]:
            ic = icl[i]
            a, b = SW2014_P4.get(ic[:4], (SW_P2.get(ic[:2], "未知"), SW_P2.get(ic[:2], "未知")))
            s1[i], s2[i], s3[i] = a, b, b
    sw["sw1"], sw["sw2"], sw["sw3"] = s1, s2, s3
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)
    l1n = sorted(set(sw["sw1"].dropna()) | {"未知"}); l2n = sorted(set(sw["sw2"].dropna()) | {"未知"}); l3n = sorted(set(sw["sw3"].dropna()) | {"未知"})
    m1, m2, m3 = {k: i for i, k in enumerate(l1n)}, {k: i for i, k in enumerate(l2n)}, {k: i for i, k in enumerate(l3n)}
    sw1 = np.full((T, N), m1["未知"], dtype=np.int16); sw2 = np.full((T, N), m2["未知"], dtype=np.int16); sw3 = np.full((T, N), m3["未知"], dtype=np.int16)
    for c6, g in sw.groupby("c6", sort=False):
        j = c6_j.get(c6)
        if j is None: continue
        for r in g.itertuples(index=False):
            i0 = int(np.searchsorted(dates, str(r.start_date)[:10], side="left"))
            if i0 < T:
                sw1[i0:, j] = m1.get(r.sw1, m1["未知"]); sw2[i0:, j] = m2.get(r.sw2, m2["未知"]); sw3[i0:, j] = m3.get(r.sw3, m3["未知"])
    np.save(f"{rdir}/sw_l1.npy", sw1); np.save(f"{rdir}/sw_l2.npy", sw2); np.save(f"{rdir}/sw_l3.npy", sw3)
    with open(f"{rdir}/sw_vocab.json", "w", encoding="utf-8") as f:
        json.dump({"sw1": l1n, "sw2": l2n, "sw3": l3n, "unk1": m1["未知"], "unk2": m2["未知"], "unk3": m3["未知"]}, f, ensure_ascii=False)
    del sw, sw1, sw2, sw3; gc.collect()

    reg = pd.read_parquet(REG2_PATH).rename(columns={"date": "date_str"})
    reg = reg[reg["date_str"] <= cutoff].copy()
    idx_df = pd.read_parquet(IDX_PATH); idx_df["date_str"] = pd.to_datetime(idx_df["date"]).dt.strftime("%Y-%m-%d")
    c300 = idx_df[(idx_df["symbol"] == "sh000300") & (idx_df["date_str"] <= cutoff)][["date_str", "open", "close"]].drop_duplicates("date_str")
    etf = pd.read_parquet(ETF_PATH)
    e300 = etf[(etf["code"] == "510300") & (etf["dt"] <= cutoff)][["dt", "open_qfq", "close_qfq"]].drop_duplicates("dt").set_index("dt")

    m = pd.DataFrame({"t_idx": np.arange(T, dtype=np.int32), "date_str": [str(d) for d in dates]}).merge(
        reg[["date_str", "driver_regime", "driver_sub_regime", "pace_regime", "regime_pair",
             "is_beta_on", "beta_intensity_0_100", "days_since_surge_start", "csi300_close"]], on="date_str", how="left"
    ).merge(c300.rename(columns={"open": "csi300_open", "close": "csi300_c_idx"}), on="date_str", how="left")
    m["csi300_close"] = m["csi300_close"].fillna(m["csi300_c_idx"])
    op, cl = m["csi300_open"].to_numpy(np.float64), m["csi300_close"].to_numpy(np.float64)
    for i in range(1, T):
        if np.isnan(op[i]) and np.isfinite(cl[i - 1]):
            d, pd_s = str(dates[i]), str(dates[i - 1])
            if d in e300.index and pd_s in e300.index:
                op[i] = cl[i - 1] * (float(e300.loc[d, "open_qfq"]) / float(e300.loc[pd_s, "close_qfq"]))
    m["csi300_open"] = op
    for H in (10, 20, 40, 60):
        m[f"csi300_fwd_{H}"] = (pd.Series(cl).shift(-(H + 1)) / pd.Series(op).shift(-1) - 1.0).astype(np.float32)
    m["year"] = m["date_str"].str.slice(0, 4).astype(int); m["ym"] = m["date_str"].str.slice(0, 7)
    m.to_parquet(f"{mdir}/aligned_regimes.parquet", index=False)

    buy = np.load(f"{rdir}/buyable_T1.npy", mmap_mode="r"); tmv = np.load(f"{rdir}/total_mv_yi.npy", mmap_mode="r")
    lm = np.array(buy) & (np.array(tmv) >= 200.0)
    lew = {}
    for H in (10, 20, 40, 60):
        rf = np.load(f"{rdir}/ret_fwd_{H}.npy", mmap_mode="r")
        arr = np.full(T, np.nan, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for t in range(T):
                mt = lm[t] & np.isfinite(rf[t])
                if mt.sum() >= 10: arr[t] = float(np.mean(rf[t, mt]))
        lew[f"large_ew_fwd_{H}"] = arr
    np.savez(f"{rdir}/large_ew_fwd.npz", **lew)
    check_mem("step0_p3_sw_regimes")
    print(f"[step0_p3 DONE] elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
