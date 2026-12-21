import json, sqlite3, re
import pandas as pd
import numpy as np

base = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
out_dir = f"{base}/backtests_astock/rd_track_leader_alpha_20261221"

# 30 iconic winners across 10 major A-share theme waves (2024-2026)
# Format: (wave_id, l1_id, wave_label, t0_req, t1_req, winner_code6, winner_name)
CASES = [
    # 1. 人形机器人 (3)
    ("W01_ROBOT", "ML_HUMANOID_ROBOT", "人形机器人", "2025-01-06", "2025-03-11", "605488", "福莱新材"),
    ("W01_ROBOT", "ML_HUMANOID_ROBOT", "人形机器人", "2025-01-06", "2025-03-11", "002896", "中大力德"),
    ("W01_ROBOT", "ML_HUMANOID_ROBOT", "人形机器人", "2025-01-06", "2025-03-11", "300953", "震裕科技"),
    # 2. 海外AI算力/光模块/PCB (4: 2 from 2025 summer, 2 from 2026 spring)
    ("W02_AI25", "ML_OVERSEAS_AI_COMPUTE", "海外AI算力2025夏", "2025-07-07", "2025-09-01", "301489", "思泉新材"),
    ("W02_AI25", "ML_OVERSEAS_AI_COMPUTE", "海外AI算力2025夏", "2025-07-07", "2025-09-01", "300502", "新易盛"),
    ("W03_AI26", "ML_OVERSEAS_AI_COMPUTE", "海外AI算力2026春", "2026-03-23", "2026-05-22", "301511", "德福科技"),
    ("W03_AI26", "ML_OVERSEAS_AI_COMPUTE", "海外AI算力2026春", "2026-03-23", "2026-05-22", "603256", "宏和科技"),
    # 3. 国产算力/DeepSeek (3)
    ("W04_DOMAI", "ML_DOMESTIC_AI_HUAWEI", "国产算力与DeepSeek", "2025-01-10", "2025-03-17", "301396", "宏景科技"),
    ("W04_DOMAI", "ML_DOMESTIC_AI_HUAWEI", "国产算力与DeepSeek", "2025-01-10", "2025-03-17", "300846", "首都在线"),
    ("W04_DOMAI", "ML_DOMESTIC_AI_HUAWEI", "国产算力与DeepSeek", "2025-01-10", "2025-03-17", "603881", "数据港"),
    # 4. 创新药 (3)
    ("W05_PHARMA", "ML_INNOVATIVE_PHARMA_CXO", "创新药", "2025-04-09", "2025-06-10", "300255", "常山药业"),
    ("W05_PHARMA", "ML_INNOVATIVE_PHARMA_CXO", "创新药", "2025-04-09", "2025-06-10", "688336", "三生国健"),
    ("W05_PHARMA", "ML_INNOVATIVE_PHARMA_CXO", "创新药", "2025-04-09", "2025-06-10", "002250", "联化科技"),
    # 5. 黄金贵金属 (3)
    ("W06_GOLD", "ML_GOLD_PRECIOUS", "黄金贵金属", "2025-12-02", "2026-01-29", "300139", "晓程科技"),
    ("W06_GOLD", "ML_GOLD_PRECIOUS", "黄金贵金属", "2025-12-02", "2026-01-29", "002716", "湖南白银"),
    ("W06_GOLD", "ML_GOLD_PRECIOUS", "黄金贵金属", "2025-12-02", "2026-01-29", "001337", "四川黄金"),
    # 6. 大消费/新消费 (3)
    ("W07_CONS", "ML_CONSUMER_NEW_RETAIL", "大消费新消费", "2025-04-07", "2025-06-06", "300972", "万辰集团"),
    ("W07_CONS", "ML_CONSUMER_NEW_RETAIL", "大消费新消费", "2025-04-07", "2025-06-06", "601579", "会稽山"),
    ("W07_CONS", "ML_CONSUMER_NEW_RETAIL", "大消费新消费", "2025-04-07", "2025-06-06", "003010", "若羽臣"),
    # 7. 商业航天 (3)
    ("W08_SPACE", "ML_COMMERCIAL_SPACE", "商业航天", "2025-11-13", "2026-01-12", "000547", "航天发展"),
    ("W08_SPACE", "ML_COMMERCIAL_SPACE", "商业航天", "2025-11-13", "2026-01-12", "301232", "飞沃科技"),
    ("W08_SPACE", "ML_COMMERCIAL_SPACE", "商业航天", "2025-11-13", "2026-01-12", "688523", "航天环宇"),
    # 8. 低空经济 (2)
    ("W09_LOWALT", "ML_LOW_ALTITUDE_EVTOL", "低空经济", "2024-02-05", "2024-04-11", "002085", "万丰奥威"),
    ("W09_LOWALT", "ML_LOW_ALTITUDE_EVTOL", "低空经济", "2024-02-05", "2024-04-11", "688070", "纵横股份"),
    # 9. 固态电池 (3)
    ("W10_SOLID", "ML_SOLID_LITHIUM_BATTERY", "固态电池", "2025-07-15", "2025-09-09", "300450", "先导智能"),
    ("W10_SOLID", "ML_SOLID_LITHIUM_BATTERY", "固态电池", "2025-07-15", "2025-09-09", "300584", "海辰药业"),
    ("W10_SOLID", "ML_SOLID_LITHIUM_BATTERY", "固态电池", "2025-07-15", "2025-09-09", "603200", "上海洗霸"),
    # 10. 可控核聚变 & 化工涨价 (3)
    ("W11_NUC", "ML_NUCLEAR_FUSION", "可控核聚变", "2025-11-26", "2026-01-23", "601399", "国机重装"),
    ("W11_NUC", "ML_NUCLEAR_FUSION", "可控核聚变", "2025-11-26", "2026-01-23", "002639", "雪人集团"),
    ("W12_CHEM", "ML_CHEMICAL_MATERIALS", "化工涨价", "2025-12-23", "2026-02-27", "002440", "闰土股份"),
]

# Explicit curated same-sector lagging old dragons / peers per wave (we verify strictly PIT & returns!)
LAGGARDS_BY_WAVE = {
    "W01_ROBOT": ["603009", "002892", "688320", "002747", "002681"],
    "W02_AI25": ["002130", "301205", "300153", "001389"],
    "W03_AI26": ["002837", "300394", "002463", "002851"],
    "W04_DOMAI": ["300339", "301236", "301153", "300348"],
    "W05_PHARMA": ["600276", "000739", "002755", "300759"],
    "W06_GOLD": ["002345", "002867", "603900", "605599"],
    "W07_CONS": ["000568", "603369", "300898", "300498"],
    "W08_SPACE": ["603131", "300045", "688636", "000901"],
    "W09_LOWALT": ["002708", "603950", "002735", "301119"],
    "W10_SOLID": ["688573", "002125", "301325", "002805"],
    "W11_NUC": ["002366", "300820", "300963", "688719"],
    "W12_CHEM": ["603260", "300037", "603225", "300437"],
}

# Load all data once
ml = pd.read_parquet(f"{base}/data/mainline_master/all_a_mainline_pit_5y.parquet",
                     columns=["as_of_date", "code6", "name", "l1_id", "l1_name", "l2_id", "l2_name", "rank_in_l1", "core_tier", "is_delisted"])
ml["as_of_date"] = pd.to_datetime(ml["as_of_date"])

ad = pd.read_parquet(f"{base}/data/cn_hk_price_db/a_daily.parquet",
                     columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "amount", "oshare"])
ad["date"] = pd.to_datetime(ad["date"])
ad = ad[ad["date"] >= "2023-01-01"].copy()
ad["code6"] = ad["ticker"].astype(str).str[:6]
ad = ad.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
px = ad.pivot(index="date", columns="code6", values="adj_close")
cls = ad.pivot(index="date", columns="code6", values="close")
osh = ad.pivot(index="date", columns="code6", values="oshare")
amt = ad.pivot(index="date", columns="code6", values="amount")
opn = ad.pivot(index="date", columns="code6", values="open")
hi = ad.pivot(index="date", columns="code6", values="high")
lo = ad.pivot(index="date", columns="code6", values="low")
dates = px.index

def td_ge(s): return dates[dates >= pd.Timestamp(s)][0]
def td_le(s): return dates[dates <= pd.Timestamp(s)][-1]

all_codes = sorted({c[5] for c in CASES} | {x for lst in LAGGARDS_BY_WAVE.values() for x in lst})
name_map = ml.sort_values("as_of_date").drop_duplicates("code6", keep="last").set_index("code6")["name"].to_dict()

# Preload preannounce, statements, broker reports for all_codes
ep = pd.read_parquet(f"{base}/data/a_earnings_preannounce_pit_2015_2026.parquet",
                     columns=["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "CHANGE_REASON_EXPLAIN", "PREDICT_CONTENT"])
ep["code6"] = ep["SECURITY_CODE"].astype(str).str.zfill(6)
ep = ep[ep["code6"].isin(all_codes)].copy()
ep["NOTICE_DATE"] = pd.to_datetime(ep["NOTICE_DATE"], errors="coerce")

ts = pd.read_parquet(f"{base}/data/a_three_statements_pit_2015_2026.parquet",
                     columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "np_yoy"])
ts["code6"] = ts["code"].astype(str).str.zfill(6)
ts = ts[ts["code6"].isin(all_codes)].copy()
ts["NOTICE_DATE"] = pd.to_datetime(ts["NOTICE_DATE"], errors="coerce")
ts["report_date"] = pd.to_datetime(ts["report_date"], errors="coerce")
ts["yr"] = ts["report_date"].dt.year
ts["md"] = ts["report_date"].dt.strftime("%m-%d")

bp = pd.read_parquet(f"{base}/data/a_broker_reports_5y_pit.parquet",
                     columns=["publish_date", "code", "org_name", "is_first_coverage", "title", "rating_change_label"])
bp["code6"] = bp["code"].astype(str).str.zfill(6)
bp = bp[bp["code6"].isin(all_codes)].copy()
bp["publish_date"] = pd.to_datetime(bp["publish_date"], errors="coerce")

# SQLite notices & IR QA
placeholders = ",".join(["?"] * len(all_codes))
con_n = sqlite3.connect(f"{base}/data/cninfo_notices_5y_pit.db")
not_df = pd.read_sql_query(
    f"SELECT sec_code, title, ann_type, trade_date_avail FROM notices WHERE sec_code IN ({placeholders}) AND trade_date_avail >= '2023-10-01'",
    con_n, params=all_codes)
con_n.close()
not_df["dt"] = pd.to_datetime(not_df["trade_date_avail"], errors="coerce")

con_q = sqlite3.connect(f"{base}/data/cninfo_ir_qa_5y_pit.db")
qa_df = pd.read_sql_query(
    f"SELECT sec_code, trade_date_avail, title, full_text FROM ir_qa WHERE sec_code IN ({placeholders}) AND trade_date_avail >= '2023-10-01'",
    con_q, params=all_codes)
con_q.close()
qa_df["dt"] = pd.to_datetime(qa_df["trade_date_avail"], errors="coerce")

# Noise title filter (to surface substantive business/capital catalysts)
NOISE_PAT = re.compile(
    r"律师|法律意见|独立董事|核查意见|募集资金|股东大会.*决议|董事会.*决议|监事会.*决议|摘要|更正|补充公告|"
    r"权益分派|分红|质押|解质|担保|关联交易|日常.*交易|理财|现金管理|续聘|会计师|章程|制度|规则|议事|"
    r"保荐|持续督导|债券|转股|付息|停牌|复牌|异常波动|股价.*波动|交易.*异动|风险提示|证券事务|证代|"
    r"审计委员会|提名委员会|薪酬与考核|战略委员会|可转债|年度报告$|半年度报告$|季度报告$|报告书$"
)

# High-signal catalyst pattern
CAT_PAT = re.compile(
    r"收购|并购|重组|重大资产|购买资产|增资|股权转让|控制权|实际控制人|要约|控股|设立|合资|参股|"
    r"定点|中标|重大合同|采购合同|订单|供货|战略合作|合作框架|许可|授权|BD|临床|批件|获批|受理|"
    r"减持|回购|增持|激励|持股|董事长|总经理|总裁|聘任|辞职|换届|扩产|投产|新建|产能|技改|"
    r"业绩预告|业绩快报|预增|扭亏|机器人|具身|灵巧手|丝杠|减速器|电子皮肤|算力|液冷|光模块|PCB|铜箔|"
    r"固态|电解质|火箭|卫星|航天|低空|eVTOL|无人机|核聚变|超导|黄金|白银|银矿|金矿|涨价|染料|"
    r"护肤|美妆|品牌|零食|黄酒|多肽|GLP|ADC|双抗|数据中心|IDC|租赁"
)

def stock_pit_profile(code6, t0, t1, l1_ew, l2_ew_map, pool_df):
    p0 = dates.get_loc(t0)
    p1 = dates.get_loc(t1)
    d_m90 = t0 - pd.Timedelta(days=90)
    d_p5 = t0 + pd.Timedelta(days=5)
    d_m270 = t0 - pd.Timedelta(days=270)

    r_wave = float(px.loc[t1, code6] / px.loc[t0, code6] - 1.0)
    pre60 = float(px.loc[t0, code6] / px.loc[dates[max(0, p0-60)], code6] - 1.0)
    hi250 = float(px.loc[dates[max(0, p0-250)]:t0, code6].max())
    dd_250 = float(px.loc[t0, code6] / hi250 - 1.0)
    mcap_yi = float(cls.loc[t0, code6] * osh.loc[t0, code6] / 1e8)
    amt20_yi = float(amt.loc[dates[max(0, p0-20)]:t0, code6].mean() / 1e8)
    w15 = dates[p0:min(p1+1, p0+15)]
    ow15 = int(((hi.loc[w15, code6] == lo.loc[w15, code6]) & (opn.loc[w15, code6] == cls.loc[w15, code6]) & (cls.loc[w15, code6] > cls.shift(1).loc[w15, code6]*1.045)).sum())
    l2_name = pool_df.loc[code6, "l2_name"] if code6 in pool_df.index else ""
    l2_id = pool_df.loc[code6, "l2_id"] if code6 in pool_df.index else ""
    rank_l1 = int(pool_df.loc[code6, "rank_in_l1"]) if code6 in pool_df.index else -1
    ex_l1 = r_wave - l1_ew
    ex_l2 = r_wave - l2_ew_map.get(l2_id, l1_ew)

    # Preannounce in [t0-90, t0+5]
    sub_ep = ep[(ep["code6"] == code6) & (ep["NOTICE_DATE"] >= d_m90) & (ep["NOTICE_DATE"] <= d_p5)].sort_values("NOTICE_DATE", ascending=False)
    ep_out = []
    for _, r in sub_ep.head(2).iterrows():
        ep_out.append({
            "notice_date": str(r["NOTICE_DATE"].date()),
            "report_date": str(r["REPORT_DATE"])[:10],
            "type": str(r["PREDICT_TYPE"]),
            "amp_low": None if pd.isna(r["ADD_AMP_LOWER"]) else round(float(r["ADD_AMP_LOWER"]), 1),
            "amp_high": None if pd.isna(r["ADD_AMP_UPPER"]) else round(float(r["ADD_AMP_UPPER"]), 1),
            "reason": str(r["CHANGE_REASON_EXPLAIN"])[:180],
        })

    # Latest financial statement strictly disclosed <= t0+5
    sub_ts = ts[(ts["code6"] == code6) & (ts["NOTICE_DATE"] <= d_p5)].sort_values(["report_date", "NOTICE_DATE"]).drop_duplicates("report_date", keep="last")
    np_info = {}
    if not sub_ts.empty:
        cur = sub_ts.iloc[-1]
        prev = sub_ts[(sub_ts["yr"] == cur["yr"] - 1) & (sub_ts["md"] == cur["md"])]
        cur_np = float(cur["PARENT_NETPROFIT"]) if pd.notna(cur["PARENT_NETPROFIT"]) else None
        cur_dnp = float(cur["DEDUCT_PARENT_NETPROFIT"]) if pd.notna(cur["DEDUCT_PARENT_NETPROFIT"]) else None
        prv_np = float(prev.iloc[-1]["PARENT_NETPROFIT"]) if not prev.empty and pd.notna(prev.iloc[-1]["PARENT_NETPROFIT"]) else None
        prv_dnp = float(prev.iloc[-1]["DEDUCT_PARENT_NETPROFIT"]) if not prev.empty and pd.notna(prev.iloc[-1]["DEDUCT_PARENT_NETPROFIT"]) else None
        yoy_np = None
        if cur_np is not None and prv_np is not None and abs(prv_np) > 1e6:
            yoy_np = round((cur_np - prv_np) / abs(prv_np) * 100, 1)
        np_info = {
            "report_date": str(cur["report_date"].date()),
            "notice_date": str(cur["NOTICE_DATE"].date()),
            "np_yi": None if cur_np is None else round(cur_np/1e8, 2),
            "prev_np_yi": None if prv_np is None else round(prv_np/1e8, 2),
            "dnp_yi": None if cur_dnp is None else round(cur_dnp/1e8, 2),
            "prev_dnp_yi": None if prv_dnp is None else round(prv_dnp/1e8, 2),
            "np_yoy_pct": yoy_np,
            "turnaround": bool(cur_np is not None and prv_np is not None and prv_np < 0 and cur_np > 0),
            "dnp_turnaround": bool(cur_dnp is not None and prv_dnp is not None and prv_dnp < 0 and cur_dnp > 0),
        }

    # Broker reports in [t0-90, t0+5] vs [t0-270, t0-90]
    sub_bp_win = bp[(bp["code6"] == code6) & (bp["publish_date"] >= d_m90) & (bp["publish_date"] <= d_p5)].sort_values("publish_date")
    sub_bp_prev = bp[(bp["code6"] == code6) & (bp["publish_date"] >= d_m270) & (bp["publish_date"] < d_m90)]
    bp_first = sub_bp_win[sub_bp_win["is_first_coverage"] == 1]
    bp_out = {
        "cnt_90d": int(len(sub_bp_win)),
        "cnt_prev180d": int(len(sub_bp_prev)),
        "first_cov_90d": int(len(bp_first)),
        "sample_titles": [f"{str(r['publish_date'].date())}[{r['org_name']}{'|首覆' if r['is_first_coverage']==1 else ''}] {str(r['title'])[:48]}" for _, r in sub_bp_win.tail(5).iterrows()],
    }

    # CNINFO notices in [t0-90, t0+5] (top substantive catalyst titles)
    sub_n = not_df[(not_df["sec_code"] == code6) & (not_df["dt"] >= d_m90) & (not_df["dt"] <= d_p5)].sort_values("dt")
    cat_titles = []
    seen_t = set()
    for _, r in sub_n.iterrows():
        t = str(r["title"]).replace(f"{code6}:", "")
        if NOISE_PAT.search(t) and not CAT_PAT.search(t):
            continue
        if CAT_PAT.search(t):
            short = f"{str(r['dt'].date())} {t[:58]}"
            if t[:25] not in seen_t:
                seen_t.add(t[:25])
                cat_titles.append(short)

    # IR QA in [t0-90, t0+5]
    sub_q = qa_df[(qa_df["sec_code"] == code6) & (qa_df["dt"] >= d_m90) & (qa_df["dt"] <= d_p5)].sort_values("dt")
    qa_snips = []
    for _, r in sub_q.tail(4).iterrows():
        txt = str(r["full_text"] or "").replace("\n", " ").replace("\r", " ")
        # pick around first catalyst keyword hit
        m = CAT_PAT.search(txt)
        if m:
            s0_pos = max(0, m.start() - 40)
            snip = txt[s0_pos:s0_pos + 180]
        else:
            snip = txt[:160]
        qa_snips.append(f"{str(r['dt'].date())} {str(r['title'])[:30]} :: {snip}")

    return {
        "code6": code6,
        "name": name_map.get(code6, code6),
        "l2_name": l2_name,
        "rank_l1_t0": rank_l1,
        "ret_wave_pct": round(r_wave*100, 1),
        "ex_l1_pct": round(ex_l1*100, 1),
        "ex_l2_pct": round(ex_l2*100, 1),
        "mcap_t0_yi": round(mcap_yi, 1),
        "amt20_t0_yi": round(amt20_yi, 2),
        "pre60_ret_pct": round(pre60*100, 1),
        "dd_from_250d_hi_pct": round(dd_250*100, 1),
        "one_word_15d": ow15,
        "preannounce_90d": ep_out,
        "latest_np_pit": np_info,
        "broker_90d": bp_out,
        "notices_total_90d": int(len(sub_n)),
        "catalyst_notices": cat_titles[:10],
        "ir_qa_cnt_90d": int(len(sub_q)),
        "ir_qa_snips": qa_snips,
    }

# Cache wave stats
wave_ctx = {}
for wid, l1, label, s0, s1 in set((c[0], c[1], c[2], c[3], c[4]) for c in CASES):
    t0 = td_ge(s0); t1 = td_le(s1)
    snap_dt = ml[(ml["l1_id"] == l1) & (ml["as_of_date"] <= t0)]["as_of_date"].max()
    pool = ml[(ml["l1_id"] == l1) & (ml["as_of_date"] == snap_dt)].drop_duplicates("code6").set_index("code6")
    codes = [c for c in pool.index if c in px.columns]
    rw = px.loc[t1, codes] / px.loc[t0, codes] - 1.0
    l1_ew = float(rw.dropna().mean())
    pool = pool.loc[codes].copy()
    pool["rw"] = rw
    l2_ew_map = pool.groupby("l2_id")["rw"].mean().to_dict()
    wave_ctx[wid] = (t0, t1, snap_dt, l1_ew, l2_ew_map, pool)

# Build 30 case records (each with 2 paired same-sector laggards!)
# Assign 2 laggards deterministically rotating through wave laggards
results = []
laggard_profiles_cache = {}
wave_counter = {}
for wid, l1, label, s0, s1, wc, wname in CASES:
    t0, t1, snap_dt, l1_ew, l2_ew_map, pool = wave_ctx[wid]
    w_prof = stock_pit_profile(wc, t0, t1, l1_ew, l2_ew_map, pool)
    l_list = LAGGARDS_BY_WAVE[wid]
    idx_w = wave_counter.get(wid, 0)
    wave_counter[wid] = idx_w + 1
    pair_codes = [l_list[idx_w % len(l_list)], l_list[(idx_w + 1) % len(l_list)]]
    pair_profs = []
    for lc in pair_codes:
        key = (wid, lc)
        if key not in laggard_profiles_cache:
            laggard_profiles_cache[key] = stock_pit_profile(lc, t0, t1, l1_ew, l2_ew_map, pool)
        pair_profs.append(laggard_profiles_cache[key])
    results.append({
        "wave_id": wid, "wave_label": label, "l1_id": l1,
        "snap_date": str(snap_dt.date()), "t0": str(t0.date()), "t1": str(t1.date()),
        "l1_ew_pct": round(l1_ew*100, 1),
        "winner": w_prof,
        "paired_laggards": pair_profs,
    })

with open(f"{out_dir}/research_tmp_30cases_raw.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# Print compact aggregate comparison (30 winners vs unique laggards)
ws = [r["winner"] for r in results]
uniq_lags = list(laggard_profiles_cache.values())
print(f"Saved {len(ws)} winners and {len(uniq_lags)} unique wave-laggard peers.")

def stats_line(label, arr):
    mcap = np.median([x["mcap_t0_yi"] for x in arr])
    amt = np.median([x["amt20_t0_yi"] for x in arr])
    pre60 = np.median([x["pre60_ret_pct"] for x in arr])
    dd250 = np.median([x["dd_from_250d_hi_pct"] for x in arr])
    rk = np.median([x["rank_l1_t0"] for x in arr if x["rank_l1_t0"] > 0])
    ep_pos = np.mean([any(e["type"] in ("预增","扭亏","略增","大幅上升") for e in x["preannounce_90d"]) for x in arr])*100
    ep_neg = np.mean([any(e["type"] in ("预减","首亏","续亏","增亏","略减") for e in x["preannounce_90d"]) for x in arr])*100
    np_turn = np.mean([x["latest_np_pit"].get("turnaround", False) or x["latest_np_pit"].get("dnp_turnaround", False) for x in arr])*100
    np_hi = np.mean([(x["latest_np_pit"].get("np_yoy_pct") or -999) > 30 for x in arr])*100
    bp_zero_prev = np.mean([x["broker_90d"]["cnt_prev180d"] == 0 for x in arr])*100
    bp_fc = np.mean([x["broker_90d"]["first_cov_90d"] > 0 for x in arr])*100
    bp_90 = np.mean([x["broker_90d"]["cnt_90d"] for x in arr])
    bp_p180 = np.mean([x["broker_90d"]["cnt_prev180d"] for x in arr])
    qa_pos = np.mean([x["ir_qa_cnt_90d"] > 0 for x in arr])*100
    print(f"  {label:10s} (n={len(arr):2d}) | mcap_med={mcap:5.1f}亿 | amt20={amt:4.2f}亿 | rankL1_med={rk:4.1f} | pre60={pre60:+5.1f}% | dd250={dd250:+5.1f}%")
    print(f"             ep_pos={ep_pos:4.1f}% ep_neg={ep_neg:4.1f}% | np_turn={np_turn:4.1f}% np>30%={np_hi:4.1f}% | bp_90={bp_90:.2f} (prev180={bp_p180:.2f}) first_cov={bp_fc:4.1f}% zero_prev={bp_zero_prev:4.1f}% | ir_qa={qa_pos:4.1f}%")

stats_line("WINNERS", ws)
stats_line("LAGGARDS", uniq_lags)
