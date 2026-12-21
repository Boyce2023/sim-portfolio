import json
import numpy as np

out_dir = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"

with open(f"{out_dir}/research_tmp_part_a.json") as f:
    part_a = json.load(f)
with open(f"{out_dir}/research_tmp_30cases_raw.json") as f:
    cases_raw = json.load(f)

# Archetype classification verified against actual PIT [T0-90d, T0+5d] data for each of the 30 winners
# Primary + secondary tags (from actual evidence, zero textbook guessing)
ARCHETYPE_MAP = {
    "605488": ("A4_跨界新赛道首覆引爆", "A6_卖方零覆盖认知跃迁"),
    "002896": ("A5_空窗老龙切换中腰", "A6_调研活跃度回升"),
    "300953": ("A4_跨界新赛道首覆引爆", "A1_扣非利润高增兑现"),
    "301489": ("A4_北美大客户放量新切", "A6_调研密集升温"),
    "300502": ("A8_利润爆表趋势主升龙", "例外_千亿大票照样翻倍"),
    "301511": ("A2_并购收购预期叠加扭亏", "A1_困境反转首次扭亏"),
    "603256": ("A3_涨价缺货利润跳升", "A8_业绩预告大超预期"),
    "301396": ("A7_极小体量低关注辨识度龙", "A5_抛弃350亿老龙切15亿小龙"),
    "300846": ("A7_极小体量低关注辨识度龙", "A5_空窗老龙切换中腰"),
    "603881": ("A5_空窗老龙切换中腰", "A7_低关注辨识度龙"),
    "300255": ("A1_减亏扭亏叠加新管线临床", "A6_卖方零覆盖认知跃迁"),
    "688336": ("A4_BD海外收益叠加管线推进", "A1_业绩预增催化"),
    "002250": ("A1_困境反转去库尾声扭亏", "A6_卖方零覆盖认知跃迁"),
    "300139": ("A3_产业链上游涨价利润迁移", "A6_卖方零覆盖认知跃迁"),
    "002716": ("A3_产业链上游涨价利润迁移", "A6_卖方零覆盖认知跃迁"),
    "001337": ("A3_产业链上游涨价利润迁移", "A1_扣非高增兑现"),
    "300972": ("A4_跨品类量贩零食爆发", "A1_扭亏叠加首覆催化"),
    "601579": ("A5_防御酒类新题材辨识度龙", "A5_抛弃千亿白酒切59亿黄酒"),
    "003010": ("A4_自有品牌爆品跨品类爆发", "A6_卖方双首覆引爆"),
    "000547": ("A7_低关注高辨识度核心载体", "A6_卖方零覆盖认知跃迁"),
    "301232": ("A7_极小体量低关注辨识度龙", "A1_扭亏叠加激励落地"),
    "688523": ("A7_极小体量低关注辨识度龙", "A5_正统中腰替代老龙"),
    "002085": ("A4_海外通航稀缺资产重估", "A5_正统整机替代汽配"),
    "688070": ("A7_极小体量低关注辨识度龙", "A1_海外订单略增"),
    "300450": ("A1_行业底部边际拐点反转", "A6_卖方集中喊拐点"),
    "300584": ("A2_合资切入固态新赛道", "A7_筹码出清_员工持股清仓"),
    "603200": ("A2_买专利设子公司切固态", "A1_业绩预增催化"),
    "601399": ("A5_老龙掉队切换大央企补位", "A6_卖方零覆盖认知跃迁"),
    "002639": ("A7_筹码出清_员工持股清仓", "A6_卖方零覆盖认知跃迁"),
    "002440": ("A3_上游染料涨价预期", "A6_调研提示行业集中格局"),
}

cases_out = []
for r in cases_raw:
    w = r["winner"]
    prim, sec = ARCHETYPE_MAP[w["code6"]]
    np_i = w["latest_np_pit"]
    dnp_yoy = None
    if np_i.get("dnp_yi") is not None and np_i.get("prev_dnp_yi") is not None and abs(np_i["prev_dnp_yi"]) > 0.01:
        dnp_yoy = round((np_i["dnp_yi"] - np_i["prev_dnp_yi"]) / abs(np_i["prev_dnp_yi"]) * 100, 1)
    cases_out.append({
        "wave_id": r["wave_id"],
        "wave_label": r["wave_label"],
        "t0": r["t0"],
        "t1": r["t1"],
        "l1_ew_pct": r["l1_ew_pct"],
        "code6": w["code6"],
        "name": w["name"],
        "l2_name": w["l2_name"],
        "ret_wave_pct": w["ret_wave_pct"],
        "ex_l1_pct": w["ex_l1_pct"],
        "ex_l2_pct": w["ex_l2_pct"],
        "mcap_t0_yi": w["mcap_t0_yi"],
        "amt20_t0_yi": w["amt20_t0_yi"],
        "rank_l1_t0": w["rank_l1_t0"],
        "pre60_ret_pct": w["pre60_ret_pct"],
        "dd_from_250d_hi_pct": w["dd_from_250d_hi_pct"],
        "one_word_15d": w["one_word_15d"],
        "latest_report_date": np_i.get("report_date"),
        "latest_np_yi": np_i.get("np_yi"),
        "latest_np_yoy_pct": np_i.get("np_yoy_pct"),
        "latest_dnp_yi": np_i.get("dnp_yi"),
        "latest_dnp_yoy_pct": dnp_yoy,
        "np_turnaround": np_i.get("turnaround"),
        "dnp_turnaround": np_i.get("dnp_turnaround"),
        "preannounce_90d": w["preannounce_90d"],
        "broker_cnt_90d": w["broker_90d"]["cnt_90d"],
        "broker_cnt_prev180d": w["broker_90d"]["cnt_prev180d"],
        "first_cov_90d": w["broker_90d"]["first_cov_90d"],
        "broker_sample_titles": w["broker_90d"]["sample_titles"][:3],
        "ir_qa_cnt_90d": w["ir_qa_cnt_90d"],
        "catalyst_notices": w["catalyst_notices"][:5],
        "archetype_primary": prim,
        "archetype_secondary": sec,
        "paired_laggards": [
            {
                "code6": l["code6"], "name": l["name"], "ret_wave_pct": l["ret_wave_pct"],
                "ex_l1_pct": l["ex_l1_pct"], "mcap_t0_yi": l["mcap_t0_yi"],
                "amt20_t0_yi": l["amt20_t0_yi"], "rank_l1_t0": l["rank_l1_t0"],
                "broker_cnt_prev180d": l["broker_90d"]["cnt_prev180d"],
                "ep_types_90d": [e["type"] for e in l["preannounce_90d"]],
                "latest_np_yoy_pct": l["latest_np_pit"].get("np_yoy_pct"),
            } for l in r["paired_laggards"]
        ],
    })

# Aggregate archetype counts
from collections import Counter
arch_counts = Counter(c["archetype_primary"] for c in cases_out)
arch_sec_counts = Counter(c["archetype_secondary"] for c in cases_out)

# Aggregate winner vs laggard metrics
ws = [r["winner"] for r in cases_raw]
lags_map = {}
for r in cases_raw:
    for l in r["paired_laggards"]:
        lags_map[(r["wave_id"], l["code6"])] = l
lags = list(lags_map.values())

def agg(arr):
    dnp_y = []
    for x in arr:
        np_i = x["latest_np_pit"]
        c, p = np_i.get("dnp_yi"), np_i.get("prev_dnp_yi")
        if c is not None and p is not None and abs(p) > 0.01:
            dnp_y.append((c - p) / abs(p) * 100)
    dnp_y = np.array(dnp_y)
    return {
        "n": len(arr),
        "mcap_t0_yi_median": round(float(np.median([x["mcap_t0_yi"] for x in arr])), 1),
        "amt20_t0_yi_median": round(float(np.median([x["amt20_t0_yi"] for x in arr])), 2),
        "rank_l1_t0_median": round(float(np.median([x["rank_l1_t0"] for x in arr if x["rank_l1_t0"] > 0])), 1),
        "pre60_ret_pct_median": round(float(np.median([x["pre60_ret_pct"] for x in arr])), 1),
        "dd_from_250d_hi_pct_median": round(float(np.median([x["dd_from_250d_hi_pct"] for x in arr])), 1),
        "preannounce_pos_90d_pct": round(float(np.mean([any(e["type"] in ("预增","扭亏","略增","大幅上升") for e in x["preannounce_90d"]) for x in arr])*100), 1),
        "preannounce_neg_90d_pct": round(float(np.mean([any(e["type"] in ("预减","首亏","续亏","增亏","略减") for e in x["preannounce_90d"]) for x in arr])*100), 1),
        "dnp_yoy_median_pct": round(float(np.median(dnp_y)), 1),
        "dnp_yoy_gt_50_pct": round(float((dnp_y > 50).mean()*100), 1),
        "dnp_yoy_lt_neg20_pct": round(float((dnp_y < -20).mean()*100), 1),
        "np_turnaround_pct": round(float(np.mean([x["latest_np_pit"].get("turnaround", False) or x["latest_np_pit"].get("dnp_turnaround", False) for x in arr])*100), 1),
        "broker_90d_mean": round(float(np.mean([x["broker_90d"]["cnt_90d"] for x in arr])), 2),
        "broker_prev180d_mean": round(float(np.mean([x["broker_90d"]["cnt_prev180d"] for x in arr])), 2),
        "broker_zero_prev180d_pct": round(float(np.mean([x["broker_90d"]["cnt_prev180d"] == 0 for x in arr])*100), 1),
        "first_coverage_90d_pct": round(float(np.mean([x["broker_90d"]["first_cov_90d"] > 0 for x in arr])*100), 1),
        "ir_qa_active_90d_pct": round(float(np.mean([x["ir_qa_cnt_90d"] > 0 for x in arr])*100), 1),
    }

summary = {
    "meta": {
        "track": "R1",
        "generated_at": "2026-12-21",
        "iron_law_zero_traditional_ratios": True,
        "financial_scope": "ONLY TAM change and Net Profit / Deducted Net Profit change (no PE/PB/PS/ROE/gross margin/debt ratio)",
        "data_sources": [
            "research_feishu_buwen_selected_roster.json",
            "a_daily.parquet (up to 2026-12-18)",
            "all_a_mainline_pit_5y.parquet (2021-01 to 2026-12-11)",
            "cninfo_notices_5y_pit.db (1.05M rows)",
            "cninfo_ir_qa_5y_pit.db (42.3K rows)",
            "a_earnings_preannounce_pit_2015_2026.parquet (151.5K rows)",
            "a_three_statements_pit_2015_2026.parquet (240.3K rows)",
            "a_broker_reports_5y_pit.parquet (102.1K rows)",
            "stock_microcap_vs_sector_driver_latest.parquet"
        ],
        "part_a_hindsight_warning": "Buwen annotated the 21 Feishu segments in late 2026; H2 +26.42pp alpha vs H1 -1.12pp confirms concurrent/ex-post selection bias. Use Part A to invert his mental filter, and rely on Part B strict PIT [T0-90d, T0+5d] for causal alpha."
    },
    "part_a_buwen_71_picks": {
        "overall_selected_vs_non_selected": {
            "selected_matched": 70, "selected_total": 71, "missing_code": "920220 (朗信电气, BSE)",
            "non_selected_pool": 210,
            "ret_ytd_pct": {"sel_mean": 5.46, "sel_med": -4.30, "non_mean": -17.22, "non_med": -24.56, "diff_mean_pp": 22.67},
            "ret_h1_pct": {"sel_mean": -14.26, "sel_med": -19.08, "non_mean": -13.14, "non_med": -23.86, "diff_mean_pp": -1.12},
            "ret_h2_pct": {"sel_mean": 24.84, "sel_med": 19.54, "non_mean": -1.58, "non_med": -0.92, "diff_mean_pp": 26.42},
            "ret_120d_pct": {"sel_mean": 24.02, "sel_med": 19.26, "non_mean": -2.58, "non_med": -3.10, "diff_mean_pp": 26.61},
            "ret_60d_pct": {"sel_mean": 20.37, "sel_med": 18.04, "non_mean": 3.04, "non_med": -0.40, "diff_mean_pp": 17.33},
            "ret_20d_pct": {"sel_mean": 23.94, "sel_med": 17.90, "non_mean": 17.22, "non_med": 12.99, "diff_mean_pp": 6.72},
            "max_40d_2026_pct": {"sel_mean": 57.27, "sel_med": 46.31, "non_mean": 37.19, "non_med": 27.78, "diff_mean_pp": 20.08},
            "mcap_yi_median": {"sel": 112.6, "sel_p25_p75": [67.4, 306.1], "non": 60.8, "non_p25_p75": [34.0, 108.2]},
            "driver_tag_sel": {"SECTOR_DRIVEN": 67, "MIXED_WEAK_SECTOR": 3},
            "preannounce_pos_2026_pct": {"sel": 31.0, "non": 34.3},
            "preannounce_neg_2026_pct": {"sel": 16.9, "non": 34.8},
            "broker_reports_2026_mean_med": {"sel": [8.5, 5.0], "non": [3.2, 1.0]},
            "has_first_coverage_2026_pct": {"sel": 39.4, "non": 22.4},
            "latest_np_yoy_2026q3_med_pct": {"sel": 0.2, "non": -3.4},
        },
        "named_12_verified_2026": [
            {"code6": "600315", "name": "上海家化", "ytd_pct": -13.4, "ret_120d_pct": 15.6, "ret_60d_pct": 8.6, "mcap_yi": 129.1, "q3_26_np_yi": 8.06, "q3_25_np_yi": 4.05, "q3_26_dnp_yi": 3.76, "q3_25_dnp_yi": 2.31, "note": "扣非+62.8%真实反转，2026-08出售丝芙兰参股股权放大归母"},
            {"code6": "003010", "name": "若羽臣", "ytd_pct": -6.9, "ret_120d_pct": 42.9, "ret_60d_pct": 8.6, "mcap_yi": 72.7, "q3_26_np_yi": 2.31, "q3_25_np_yi": 1.05, "note": "自有品牌绽家/斐萃放量，归母+120.9%"},
            {"code6": "603983", "name": "丸美生物", "ytd_pct": -14.0, "ret_120d_pct": 28.6, "ret_60d_pct": 0.0, "mcap_yi": 113.4, "q3_26_np_yi": 1.37, "q3_25_np_yi": 2.44, "q3_26_dnp_yi": 0.73, "q3_25_dnp_yi": 2.14, "note": "扣非回落但120d+28.6%，筹码驱动阶段弹性"},
            {"code6": "002612", "name": "朗姿股份", "ytd_pct": -5.4, "ret_120d_pct": 55.9, "ret_60d_pct": 11.7, "mcap_yi": 46.9, "q3_26_np_yi": 2.03, "q3_25_np_yi": 9.88, "q3_26_dnp_yi": 2.61, "q3_25_dnp_yi": 1.72, "note": "表观归母跌79.4%是因2025年一次性收益，扣非实增+51.7%印证下游受益上游降价"},
            {"code6": "603119", "name": "浙江荣泰", "ytd_pct": -26.4, "ret_120d_pct": -2.1, "ret_60d_pct": 20.1, "mcap_yi": 308.7, "q3_26_np_yi": 2.45, "q3_25_np_yi": 2.03, "q3_26_dnp_yi": 2.39, "q3_25_dnp_yi": 1.88, "note": "2025-07收购金力智能15%且扣非+27.1%"},
            {"code6": "603667", "name": "五洲新春", "ytd_pct": -11.0, "ret_120d_pct": -3.0, "ret_60d_pct": 23.1, "mcap_yi": 227.7, "q3_26_np_yi": 9.83, "q3_25_np_yi": 0.98, "q3_26_dnp_yi": 0.70, "q3_25_dnp_yi": 0.91, "note": "归母+898%为非经常收益，扣非实为-23.1%，警惕假拐点"},
            {"code6": "603926", "name": "铁流股份", "ytd_pct": 45.9, "ret_120d_pct": 39.2, "ret_60d_pct": 44.8, "mcap_yi": 57.1, "q3_26_np_yi": 0.93, "q3_25_np_yi": 0.76, "note": "筹码小57亿减速器供应商，20d+83.2%"},
            {"code6": "300508", "name": "维宏股份", "ytd_pct": 48.2, "ret_120d_pct": 1.0, "ret_60d_pct": 40.4, "mcap_yi": 45.1, "q3_26_np_yi": 0.11, "q3_25_np_yi": 0.75, "q3_26_dnp_yi": 0.19, "q3_25_dnp_yi": 0.46, "note": "Sharpa灵巧手弹性标，header提到但未下划线"},
            {"code6": "300461", "name": "田中精机", "ytd_pct": 160.8, "ret_120d_pct": 24.8, "ret_60d_pct": 49.3, "mcap_yi": 72.0, "q3_26_np_yi": 0.03, "q3_25_np_yi": 0.05, "q3_26_dnp_yi": 0.00, "q3_25_dnp_yi": 0.02, "note": "零利润但T链绕线设备稀缺辨识度，max40d+210.5%"},
            {"code6": "603051", "name": "鹿山新材", "ytd_pct": 51.8, "ret_120d_pct": 67.6, "ret_60d_pct": 35.2, "mcap_yi": 52.0, "q3_26_np_yi": 0.62, "q3_25_np_yi": 0.12, "q3_26_dnp_yi": 0.47, "q3_25_dnp_yi": -0.05, "note": "2025年扣非亏0.97亿，2026中报预增公告扣非+1452%~2228%真反转叠加电子皮肤"},
            {"code6": "605499", "name": "东鹏饮料", "ytd_pct": -40.5, "ret_120d_pct": 7.1, "ret_60d_pct": 9.0, "mcap_yi": 795.3, "q3_26_np_yi": 41.45, "q3_25_np_yi": 37.61, "note": "A股软饮唯一大票防守，弹性偏弱"},
            {"code6": "300972", "name": "万辰集团", "ytd_pct": -17.4, "ret_120d_pct": -3.3, "ret_60d_pct": -2.2, "mcap_yi": 298.2, "q3_26_np_yi": 18.38, "q3_25_np_yi": 8.55, "note": "2025主升浪后2026高位消化，净利仍+115%"},
        ],
        "blue_note_motifs_out_of_87_notes": {
            "游资_机游共振_连板高度": {"notes": 28, "segs": 18},
            "机构票_价值配置_公募": {"notes": 21, "segs": 15},
            "海外链_T链_O链_北美": {"notes": 16, "segs": 8},
            "老龙弹性差_盘子大": {"notes": 12, "segs": 8},
            "筹码小_中腰体量_小票弹性": {"notes": 12, "segs": 10},
            "并表_入股_控股_体外资产": {"notes": 11, "segs": 9},
            "新龙_新进入_新晋_跨界": {"notes": 10, "segs": 8},
            "国产替代_国内链": {"notes": 7, "segs": 6},
            "困境反转_去库存_下游转移": {"notes": 6, "segs": 5},
            "上游原材料_蹭概念_脱钩": {"notes": 6, "segs": 6},
        },
        "anchors": part_a["anchors"],
        "segments_21": part_a["seg_results"],
        "notable_missed_non_selected_peers": [
            {"seg": "减速器与轴承", "code6": "603666?", "name": "天创股份", "ytd_pct": 118.7, "reason": "蓝字点名大股东体外有T链减速器，未划下划线"},
            {"seg": "减速器与轴承", "name": "宁波东力", "ret_60d_pct": 138.0, "reason": "蓝字点名跨界T链，未划下划线"},
            {"seg": "灵巧手与腱绳", "name": "福赛科技", "ytd_pct": 130.3, "reason": "蓝字点名T链主要股，未划下划线"},
            {"seg": "灵巧手与腱绳", "name": "德尔股份", "ytd_pct": 67.6, "reason": "蓝字点名T链主要股，未划下划线"},
            {"seg": "灵巧手与腱绳", "name": "飞亚达", "ytd_pct": 67.0, "reason": "蓝字点名国内外T1灵巧手，未划下划线"},
            {"seg": "轻量化壳体与热管理", "name": "同星科技", "ytd_pct": 96.2, "reason": "蓝字说新进入T链暴涨但还没形成记忆"},
            {"seg": "整机本体与总装", "name": "锋龙股份", "ytd_pct": 62.9, "reason": "蓝字点名优必选控股，未划下划线"},
            {"seg": "整机本体与总装", "name": "宇树科技", "ret_60d_pct": 41.8, "reason": "2026年8月上市新股，60d领先"},
            {"seg": "速冻预制与肉制品", "name": "安井食品", "ytd_pct": 21.6, "reason": "蓝字提到大票最稳定，未划下划线"},
            {"seg": "美妆护肤与个护消费", "name": "登康口腔", "ytd_pct": -1.7, "ret_60d_pct": 27.2, "reason": "蓝字归为防御没弹性，实际跑赢美妆均值"},
            {"seg": "百货购物中心与新零售", "name": "新华百货", "ytd_pct": 20.5, "reason": "未入选，YTD与60d均跑赢国芳集团"},
            {"seg": "调味品与复合调味料", "name": "中炬高新", "ytd_pct": 17.3, "reason": "未划下划线，YTD大幅跑赢海天味业"},
        ],
    },
    "part_b_30_breakout_leaders": {
        "aggregate_winners_vs_laggards": {
            "winners": agg(ws),
            "laggards": agg(lags),
        },
        "archetype_primary_counts": dict(arch_counts),
        "archetype_secondary_counts": dict(arch_sec_counts),
        "cases_30": cases_out,
    }
}

# Remove the typo code6 placeholder from notable_missed
for x in summary["part_a_buwen_71_picks"]["notable_missed_non_selected_peers"]:
    if "code6" in x and "?" in x["code6"]:
        del x["code6"]

with open(f"{out_dir}/research_leader_case_summary.json", "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("Wrote research_leader_case_summary.json successfully.")
print("Winners vs Laggards aggregate:")
print("  WINNERS :", summary["part_b_30_breakout_leaders"]["aggregate_winners_vs_laggards"]["winners"])
print("  LAGGARDS:", summary["part_b_30_breakout_leaders"]["aggregate_winners_vs_laggards"]["laggards"])
print("Primary archetypes:", dict(arch_counts))
