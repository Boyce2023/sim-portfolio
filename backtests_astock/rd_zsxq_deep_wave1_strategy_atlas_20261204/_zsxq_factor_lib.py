#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_zsxq_factor_lib.py — Strict PIT (<09:25) 130-Factor ZSXQ + Capital-Flow Atlas Builder."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import re
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

RE_RMB = re.compile(r"\d+(?:\.\d+)?\s*(?:亿|万元|亿元|美金|美元)")
RE_PCT = re.compile(r"\d+(?:\.\d+)?\s*%")
RE_PRICE = re.compile(r"涨价|提价|上调报价|调价|缺货|紧缺|供不应求|排产|满产|扩产|产能紧张|交期延长")
RE_ORDER = re.compile(r"中标|签约|签署|订单|定点|合作|供货|入围|获批|量产|出货|交付|大单")
RE_EARN = re.compile(r"预增|超预期|暴增|翻倍|净利润|营收|同比\+|环比\+|扭亏|业绩预告|快报")
RE_TIER1 = re.compile(r"英伟达|Nvidia|NVIDIA|GB200|GB300|Rubin|华为|昇腾|鸿蒙|台积电|TSMC|特斯拉|Tesla|Optimus|苹果|Apple|字节|豆包|SpaceX|星链|OpenAI|Google|谷歌|AMD|博通|Broadcom|微软|亚马逊|Meta")
RE_HYPE = re.compile(r"传闻|小作文|据说|网传|或将|有望|想象空间|概念|题材|情绪|接力|连板|龙头|妖股|高标")
RE_INST = re.compile(r"调研|纪要|路演|电话会|专家|券商|研究所|中信|华泰|国泰|广发|招商|中金|海通|天风|长江|东吴|高盛|摩根")
RE_OVS = re.compile(r"美股|纳斯达克|标普|隔夜|英伟达大涨|美债|美联储|关税|出口|出海|海外")
RE_RISK = re.compile(r"减持|问询函|监管|警示|立案|亏损|下修|违约|诉讼|质押|解禁|退市|避雷|暴雷|风险提示|澄清|否认")

FACTOR_META: list[tuple[str, str, str]] = [
    # Family 1 (28): Channel-specific overnight & 60d-burst
    ("f1_01_share_all", "F1_ChannelBurst", "Overnight total mention share (bps)"),
    ("f1_02_wshare_all", "F1_ChannelBurst", "Specificity-weighted overnight share"),
    ("f1_03_burst60_all", "F1_ChannelBurst", "Total mention 60d burst multiple"),
    ("f1_04_wburst60_all", "F1_ChannelBurst", "Weighted mention 60d burst multiple"),
    ("f1_05_share_price", "F1_ChannelBurst", "Price-hike channel overnight share"),
    ("f1_06_burst60_price", "F1_ChannelBurst", "Price-hike channel 60d burst"),
    ("f1_07_share_order", "F1_ChannelBurst", "Order-catalyst channel overnight share"),
    ("f1_08_burst60_order", "F1_ChannelBurst", "Order-catalyst channel 60d burst"),
    ("f1_09_share_report", "F1_ChannelBurst", "Research-report channel overnight share"),
    ("f1_10_burst60_report", "F1_ChannelBurst", "Research-report channel 60d burst"),
    ("f1_11_share_policy", "F1_ChannelBurst", "Policy-macro channel overnight share"),
    ("f1_12_burst60_policy", "F1_ChannelBurst", "Policy-macro channel 60d burst"),
    ("f1_13_share_risk", "F1_ChannelBurst", "Risk-alert/bearish overnight share"),
    ("f1_14_burst60_risk", "F1_ChannelBurst", "Risk-alert/bearish 60d burst"),
    ("f1_15_share_review", "F1_ChannelBurst", "Market-review channel overnight share"),
    ("f1_16_burst60_pos", "F1_ChannelBurst", "Positive channels (price+order+report) 60d burst"),
    ("f1_17_wburst60_pos", "F1_ChannelBurst", "Weighted positive channels 60d burst"),
    ("f1_18_share_pos_3d", "F1_ChannelBurst", "3d rolling positive mention share"),
    ("f1_19_share_pos_5d", "F1_ChannelBurst", "5d rolling positive mention share"),
    ("f1_20_share_pos_10d", "F1_ChannelBurst", "10d rolling positive mention share"),
    ("f1_21_burst60_3d_pos", "F1_ChannelBurst", "3d positive share / 60d baseline"),
    ("f1_22_share_focus", "F1_ChannelBurst", "Focused (n_tk<=3) overnight share"),
    ("f1_23_burst60_focus", "F1_ChannelBurst", "Focused (n_tk<=3) 60d burst"),
    ("f1_24_net_bull_minus_risk", "F1_ChannelBurst", "Weighted bullish minus risk share"),
    ("f1_25_sw2_share_pos", "F1_ChannelBurst", "SW2 sector positive overnight share"),
    ("f1_26_sw2_burst60_pos", "F1_ChannelBurst", "SW2 sector positive 60d burst"),
    ("f1_27_sw2_burst60_price", "F1_ChannelBurst", "SW2 sector price-hike 60d burst"),
    ("f1_28_sw2_burst60_order", "F1_ChannelBurst", "SW2 sector order-catalyst 60d burst"),
    # Family 2 (20): Text Hardness & Numerical Magnitude
    ("f2_01_hard_rmb_share", "F2_TextHardness", "Concrete RMB/USD figure share"),
    ("f2_02_hard_pct_share", "F2_TextHardness", "Quantitative % number share"),
    ("f2_03_price_hike_kw_share", "F2_TextHardness", "Price-hike/shortage keyword share"),
    ("f2_04_order_kw_share", "F2_TextHardness", "Order/delivery keyword share"),
    ("f2_05_earnings_kw_share", "F2_TextHardness", "Earnings-surprise keyword share"),
    ("f2_06_tier1_chain_share", "F2_TextHardness", "Tier-1 anchor chain (NV/HW/TSMC/TSLA/AAPL) share"),
    ("f2_07_tier1_burst60", "F2_TextHardness", "Tier-1 anchor chain 60d burst"),
    ("f2_08_ocr_chars_log", "F2_TextHardness", "Log1p OCR table/chart chars"),
    ("f2_09_text_report_share", "F2_TextHardness", "Deep text report share"),
    ("f2_10_has_pdf_share", "F2_TextHardness", "PDF research attachment share"),
    ("f2_11_research_inst_share", "F2_TextHardness", "Institutional broker/survey keyword share"),
    ("f2_12_vague_hype_share", "F2_TextHardness", "Vague rumor/hype keyword share"),
    ("f2_13_solid_to_flaky_ratio", "F2_TextHardness", "Hard-fact to vague-hype ratio"),
    ("f2_14_hard_minus_hype_share", "F2_TextHardness", "Hard-fact share minus hype share"),
    ("f2_15_risk_kw_share", "F2_TextHardness", "Explicit risk-keyword share"),
    ("f2_16_author_div", "F2_TextHardness", "Unique overnight authors mentioning stock"),
    ("f2_17_avg_post_len_log", "F2_TextHardness", "Mean log1p text length"),
    ("f2_18_max_spec_wt", "F2_TextHardness", "Max 1/sqrt(n_tk) specificity"),
    ("f2_19_single_stock_post", "F2_TextHardness", "Dedicated single-stock post share"),
    ("f2_20_sw2_hard_share", "F2_TextHardness", "SW2 sector hard-fact share"),
    # Family 3 (14): Overseas & Time-Bucket Precision
    ("f3_01_preopen_share", "F3_TimeOverseas", "PRE_OPEN (00:00-09:25) share"),
    ("f3_02_preopen_burst60", "F3_TimeOverseas", "PRE_OPEN 60d burst"),
    ("f3_03_preopen_ratio", "F3_TimeOverseas", "PRE_OPEN / total overnight ratio"),
    ("f3_04_postclose_share", "F3_TimeOverseas", "POST_CLOSE (T-1 evening) share"),
    ("f3_05_non_tradeday_share", "F3_TimeOverseas", "NON_TRADE_DAY weekend/holiday share"),
    ("f3_06_late_morning_07_0925", "F3_TimeOverseas", "Fresh 07:00-09:25 morning call share"),
    ("f3_07_overseas_kw_share", "F3_TimeOverseas", "Overseas-linked keyword share"),
    ("f3_08_overseas_burst60", "F3_TimeOverseas", "Overseas-linked 60d burst"),
    ("f3_09_sw2_preopen_share", "F3_TimeOverseas", "SW2 sector PRE_OPEN share"),
    ("f3_10_sw2_overseas_share", "F3_TimeOverseas", "SW2 sector overseas-linked share"),
    ("f3_11_intraday_t1_share", "F3_TimeOverseas", "T-1 INTRADAY share (strictly lagged)"),
    ("f3_12_overnight_vs_t1_intraday", "F3_TimeOverseas", "Overnight / (T-1 intraday + 1bps) jump"),
    ("f3_13_weekend_ferment_x_tier1", "F3_TimeOverseas", "Weekend fermentation x tier-1 chain"),
    ("f3_14_preopen_x_hard", "F3_TimeOverseas", "PRE_OPEN x hard-fact share"),
    # Family 4 (16): Multi-Wave Reflexivity & Decay Half-Life
    ("f4_01_days_since_last_pos", "F4_ReflexivityDecay", "Days since last positive mention (<=T-1)"),
    ("f4_02_first_mention_30d", "F4_ReflexivityDecay", "30d quiet then >=2x positive burst"),
    ("f4_03_first_mention_10d", "F4_ReflexivityDecay", "10d quiet then >=2x weighted positive burst"),
    ("f4_04_waves_5d_prev", "F4_ReflexivityDecay", "Confirmed catalyst+money waves [T-5..T-1]"),
    ("f4_05_waves_10d_prev", "F4_ReflexivityDecay", "Confirmed catalyst+money waves [T-10..T-1]"),
    ("f4_06_pos_days_5d", "F4_ReflexivityDecay", "Positive mention days in [T-5..T-1]"),
    ("f4_07_pos_days_10d", "F4_ReflexivityDecay", "Positive mention days in [T-10..T-1]"),
    ("f4_08_pos_days_20d", "F4_ReflexivityDecay", "Positive mention days in [T-20..T-1]"),
    ("f4_09_repeater_ratio", "F4_ReflexivityDecay", "3d / (10d + 1) chatter concentration"),
    ("f4_10_decay_1d_vs_3d", "F4_ReflexivityDecay", "Today share vs 3d avg acceleration"),
    ("f4_11_decay_3d_vs_10d", "F4_ReflexivityDecay", "3d avg vs 10d avg persistence"),
    ("f4_12_cat_persistence", "F4_ReflexivityDecay", "Consecutive positive mention days ending T"),
    ("f4_13_spiral_break_stk", "F4_ReflexivityDecay", "Stock good-news + post-rally dump spiral break"),
    ("f4_14_spiral_break_sw2", "F4_ReflexivityDecay", "SW2 F_spiral_break_alert (T-1)"),
    ("f4_15_sw2_cat_waves_10d", "F4_ReflexivityDecay", "SW2 F_catalyst_waves_10d (T-1)"),
    ("f4_16_sw2_news_to_flow", "F4_ReflexivityDecay", "SW2 F_news_to_flow_spiral (T-1)"),
    # Family 5 (24): Money-First Interaction Factors
    ("f5_01_wburst_x_amtr", "F5_MoneyInteraction", "log1p(wburst60_pos) x log1p(prev_amt_ratio_20d)"),
    ("f5_02_wburst_x_ret1d", "F5_MoneyInteraction", "log1p(wburst60_pos) x prev_ret_1d"),
    ("f5_03_burst_x_money_up", "F5_MoneyInteraction", "Burst>=2 & amtr>=1.2 & prev_ret_1d>0"),
    ("f5_04_hard_x_money_up", "F5_MoneyInteraction", "log1p(hard_share) x amtr x (ret1d>0)"),
    ("f5_05_burst_x_mild_open", "F5_MoneyInteraction", "Burst x mild open kernel around +1.5%"),
    ("f5_06_burst_x_div_open", "F5_MoneyInteraction", "Burst x morning divergence dip max(0,-open_ret)"),
    ("f5_07_burst_x_high_chase", "F5_MoneyInteraction", "Burst x high-open chase max(0,open_ret-4%)"),
    ("f5_08_burst_x_lhb_inst", "F5_MoneyInteraction", "Burst x T-1 LHB institutional net buy"),
    ("f5_09_burst_x_lhb_youzi", "F5_MoneyInteraction", "Burst x T-1 LHB youzi net buy"),
    ("f5_10_burst_x_lhb_quant", "F5_MoneyInteraction", "Burst x T-1 LHB quant net flow"),
    ("f5_11_burst_x_low_lasa", "F5_MoneyInteraction", "Burst x low Lasa retail ratio"),
    ("f5_12_burst_x_fund_pm", "F5_MoneyInteraction", "Burst x Top50 PM fund count"),
    ("f5_13_burst_x_rz_flow", "F5_MoneyInteraction", "Burst x T-1 margin net buy"),
    ("f5_14_burst_x_mkt_bps", "F5_MoneyInteraction", "Burst x market turnover share bps"),
    ("f5_15_burst_x_seal_qual", "F5_MoneyInteraction", "Burst x early clean seal quality"),
    ("f5_16_burst_x_sw2_flow", "F5_MoneyInteraction", "Burst x SW2 2d amt share change"),
    ("f5_17_burst_x_sw2_spread", "F5_MoneyInteraction", "Burst x SW2 2d up/down spread"),
    ("f5_18_burst_x_sw2_rel2d", "F5_MoneyInteraction", "Burst x SW2 2d rel strength"),
    ("f5_19_sw2_burst_x_sw2_flow", "F5_MoneyInteraction", "SW2 burst x SW2 2d amt share change"),
    ("f5_20_sw2_burst_x_stk_lead", "F5_MoneyInteraction", "SW2 burst x stock market turnover bps"),
    ("f5_21_preopen_x_mild_open", "F5_MoneyInteraction", "PRE_OPEN burst x mild open [-2%, +4%]"),
    ("f5_22_price_hike_x_inst", "F5_MoneyInteraction", "Price-hike burst x institutional fund count"),
    ("f5_23_order_x_midcap", "F5_MoneyInteraction", "Order burst x midcap (30-300yi)"),
    ("f5_24_sw2_morning_breadth_x_z", "F5_MoneyInteraction", "SW2 09:25 strong frac x SW2 ZSXQ burst"),
    # Family 6 (14): Crowding & Contrarian Veto Factors
    ("f6_01_crowd_3d_x_rally5", "F6_CrowdingVeto", "3d share rank x max(0, prev_ret_5d)"),
    ("f6_02_crowd_3d_x_rally10", "F6_CrowdingVeto", "3d share rank x max(0, prev_ret_10d)"),
    ("f6_03_crowd_top10_rally15", "F6_CrowdingVeto", "3d share top decile & prev_ret_5d>=15%"),
    ("f6_04_buzz_shrink_vol", "F6_CrowdingVeto", "Burst x shrinking volume (amtr<1.0)"),
    ("f6_05_buzz_price_drop", "F6_CrowdingVeto", "Burst x T-1 price drop"),
    ("f6_06_buzz_intraday_dump", "F6_CrowdingVeto", "Burst x T-1 intraday fade"),
    ("f6_07_buzz_lasa_trap", "F6_CrowdingVeto", "3d share x Lasa retail buy %"),
    ("f6_08_buzz_open_gap_exhaust", "F6_CrowdingVeto", "3d share x morning gap up"),
    ("f6_09_hype_x_rally5", "F6_CrowdingVeto", "Vague hype share x 5d rally"),
    ("f6_10_risk_x_rally5", "F6_CrowdingVeto", "Risk-alert count x 5d rally"),
    ("f6_11_sw2_crowd_3d", "F6_CrowdingVeto", "SW2 3d ZSXQ share minus SW2 price strength"),
    ("f6_12_inst_sell_into_buzz", "F6_CrowdingVeto", "Burst x T-1 LHB inst net sell"),
    ("f6_13_quant_sell_into_buzz", "F6_CrowdingVeto", "Burst x T-1 LHB quant net sell"),
    ("f6_14_high_open_no_money", "F6_CrowdingVeto", "Burst>=2 & open>=3% & T-1 amtr<1.0"),
    # Family 7 (14): Macro / Market-Wide ZSXQ Regime Factors
    ("f7_01_mkt_ov_volume_z60", "F7_MacroRegime", "Market overnight ZSXQ count / 60d mean"),
    ("f7_02_mkt_solid_to_flaky", "F7_MacroRegime", "Market hard-fact / vague-hype posts ratio"),
    ("f7_03_mkt_bull_share", "F7_MacroRegime", "Market bullish fraction of ticker posts"),
    ("f7_04_mkt_risk_spike", "F7_MacroRegime", "Market risk-alert share / 20d mean"),
    ("f7_05_mkt_price_hike_share", "F7_MacroRegime", "Market price-hike channel share"),
    ("f7_06_mkt_order_share", "F7_MacroRegime", "Market order-catalyst channel share"),
    ("f7_07_mkt_policy_spike", "F7_MacroRegime", "Market policy channel share / 20d mean"),
    ("f7_08_mkt_preopen_ratio", "F7_MacroRegime", "Market PRE_OPEN fraction of overnight posts"),
    ("f7_09_mkt_overseas_share", "F7_MacroRegime", "Market overseas-linked post share"),
    ("f7_10_mkt_news_hit_rate_3d", "F7_MacroRegime", "Trailing 3d news-burst intraday hit rate"),
    ("f7_11_mkt_news_hit_rate_5d", "F7_MacroRegime", "Trailing 5d news-burst intraday hit rate"),
    ("f7_12_mkt_news_ret_3d", "F7_MacroRegime", "Trailing 3d news-burst intraday excess return"),
    ("f7_13_mkt_hype_to_hard_chg", "F7_MacroRegime", "3d vs 20d market hype/hard ratio change"),
    ("f7_14_mkt_breadth_concentrate", "F7_MacroRegime", "Top-10 stock share of overnight ZSXQ mentions"),
]
FACTOR_NAMES = [f[0] for f in FACTOR_META]
assert len(FACTOR_NAMES) == 130
assert len(set(FACTOR_NAMES)) == 130


def parse_zsxq_overnight_and_intraday(zsxq_df: pd.DataFrame, cal_dates: list[str], max_dt: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Strictly PIT (< dt 09:25) parsing of ZSXQ posts into:
      1) ov_exp: exploded overnight (POST_CLOSE, PRE_OPEN, NON_TRADE_DAY) ticker rows mapped to dt=next_open_trade_date <= max_dt
      2) ov_posts: post-level overnight rows (including non-ticker macro/policy posts) mapped to dt <= max_dt
      3) intra_exp: T-1 INTRADAY ticker rows strictly mapped via cal_dates[i+1] (zero same-day leakage!)
    """
    z = zsxq_df.copy()
    z = z[z["parsed_time"].astype(str) <= f"{max_dt} 09:25"].copy()

    full_txt = (
        z["orig_text"].fillna("").astype(str) + " "
        + z["clean_text"].fillna("").astype(str) + " "
        + z["ocr_text"].fillna("").astype(str) + " "
        + z["file_names"].fillna("").astype(str)
    )
    z["has_rmb"] = full_txt.str.contains(RE_RMB, regex=True).astype(np.float32)
    z["has_pct"] = full_txt.str.contains(RE_PCT, regex=True).astype(np.float32)
    z["has_price_kw"] = full_txt.str.contains(RE_PRICE, regex=True).astype(np.float32)
    z["has_order_kw"] = full_txt.str.contains(RE_ORDER, regex=True).astype(np.float32)
    z["has_earn_kw"] = full_txt.str.contains(RE_EARN, regex=True).astype(np.float32)
    z["has_tier1"] = full_txt.str.contains(RE_TIER1, regex=True).astype(np.float32)
    z["has_hype"] = full_txt.str.contains(RE_HYPE, regex=True).astype(np.float32)
    z["has_inst"] = full_txt.str.contains(RE_INST, regex=True).astype(np.float32)
    z["has_ovs"] = full_txt.str.contains(RE_OVS, regex=True).astype(np.float32)
    z["has_risk_kw"] = full_txt.str.contains(RE_RISK, regex=True).astype(np.float32)
    z["has_pdf"] = (z["file_names"].fillna("").str.len() > 0).astype(np.float32)
    z["is_rep"] = z["is_text_report"].eq(True).astype(np.float32)
    z["txt_len_log"] = np.log1p(full_txt.str.len().to_numpy(np.float32))
    z["ocr_log"] = np.log1p(np.maximum(0.0, pd.to_numeric(z["ocr_chars"], errors="coerce").fillna(0.0).to_numpy(np.float32)))
    z["is_hard"] = ((z["has_rmb"] + z["has_order_kw"] + z["has_price_kw"] + z["has_earn_kw"] + z["is_rep"]) >= 2.0).astype(np.float32)

    z["ch_order"] = (z["category"] == "订单催化").astype(np.float32)
    z["ch_price"] = (z["category"] == "涨价缺货").astype(np.float32)
    z["ch_report"] = (z["category"] == "研报纪要").astype(np.float32)
    z["ch_policy"] = (z["category"] == "政策宏观").astype(np.float32)
    z["ch_review"] = (z["category"] == "盘面复盘").astype(np.float32)
    z["ch_risk"] = ((z["category"] == "避雷风险") | z["sentiment"].isin(["bearish", "risk_alert"])).astype(np.float32)
    z["ch_bull"] = (z["sentiment"] == "bullish").astype(np.float32)
    z["ch_pos"] = ((z["ch_order"] + z["ch_price"] + z["ch_report"]) > 0).astype(np.float32)

    ov_mask = (
        z["session_bucket"].isin(["POST_CLOSE", "PRE_OPEN", "NON_TRADE_DAY"])
        & (z["next_open_trade_date"] <= max_dt)
        & (z["parsed_time"] < (z["next_open_trade_date"] + " 09:25"))
    )
    ov = z.loc[ov_mask].copy()
    ov["dt"] = ov["next_open_trade_date"].astype(str).str[:10]
    ov["is_preopen"] = (ov["session_bucket"] == "PRE_OPEN").astype(np.float32)
    ov["is_postclose"] = (ov["session_bucket"] == "POST_CLOSE").astype(np.float32)
    ov["is_nontrade"] = (ov["session_bucket"] == "NON_TRADE_DAY").astype(np.float32)
    hhmm = ov["parsed_time"].astype(str).str.slice(11, 16).str.replace(":", "", regex=False)
    hhmm_num = pd.to_numeric(hhmm, errors="coerce").fillna(0).to_numpy(np.int32)
    ov["is_late_morn"] = ((ov["session_bucket"] == "PRE_OPEN") & (hhmm_num >= 700) & (hhmm_num < 925)).astype(np.float32)

    ov_tk = ov[ov["tickers"].fillna("").str.len() > 0].copy()
    ov_tk["n_tk"] = ov_tk["tickers"].str.count(",") + 1
    ov_tk["wt"] = 1.0 / np.sqrt(np.maximum(ov_tk["n_tk"].to_numpy(np.float32), 1.0))
    ov_tk["is_focus"] = (ov_tk["n_tk"] <= 3).astype(np.float32)
    ov_tk["is_single"] = (ov_tk["n_tk"] == 1).astype(np.float32)
    ov_tk["c6_list"] = ov_tk["tickers"].str.split(",")
    ov_exp = ov_tk.explode("c6_list")
    ov_exp["c6"] = ov_exp["c6_list"].astype(str).str.strip().str.zfill(6)
    ov_exp = ov_exp[ov_exp["c6"].str.match(r"^(00|60|300|301|302|688|689)\d{3,4}$")].copy()
    ov_exp["c6"] = ov_exp["c6"].str.slice(0, 6)

    # Strictly lagged T-1 INTRADAY posts mapped via cal_dates[i+1]
    next_map = {cal_dates[i]: cal_dates[i + 1] for i in range(len(cal_dates) - 1)}
    intra = z[(z["session_bucket"] == "INTRADAY") & (z["tickers"].fillna("").str.len() > 0)].copy()
    intra["dt"] = intra["parsed_time"].astype(str).str[:10].map(next_map)
    intra = intra[intra["dt"].notna() & (intra["dt"] <= max_dt) & (intra["parsed_time"] < (intra["dt"] + " 09:25"))].copy()
    intra["n_tk"] = intra["tickers"].str.count(",") + 1
    intra["wt"] = 1.0 / np.sqrt(np.maximum(intra["n_tk"].to_numpy(np.float32), 1.0))
    intra["c6_list"] = intra["tickers"].str.split(",")
    intra_exp = intra.explode("c6_list")
    intra_exp["c6"] = intra_exp["c6_list"].astype(str).str.strip().str.zfill(6)
    intra_exp = intra_exp[intra_exp["c6"].str.match(r"^(00|60|300|301|302|688|689)\d{3,4}$")].copy()
    intra_exp["c6"] = intra_exp["c6"].str.slice(0, 6)
    return ov_exp, ov, intra_exp




def _to_share_bps(df: pd.DataFrame, col: str) -> np.ndarray:
    tot = df.groupby("dt")[col].transform("sum").to_numpy(np.float64)
    val = df[col].to_numpy(np.float64)
    out = np.zeros_like(val, dtype=np.float64)
    ok = (tot > 0.0) & np.isfinite(tot) & np.isfinite(val)
    out[ok] = val[ok] / tot[ok] * 10000.0
    return out


def _grp_lag_roll(df: pd.DataFrame, grp: str, vals: np.ndarray, win: int, agg: str = "mean") -> np.ndarray:
    df["_tmp_v"] = np.asarray(vals, dtype=np.float64)
    df["_tmp_l"] = df.groupby(grp, sort=False)["_tmp_v"].shift(1)
    r = df.groupby(grp, sort=False)["_tmp_l"].rolling(win, min_periods=1)
    res = (r.mean() if agg == "mean" else r.sum()).reset_index(level=0, drop=True).fillna(0.0).to_numpy(np.float64)
    df.drop(columns=["_tmp_v", "_tmp_l"], inplace=True)
    return res


def _grp_roll_sum(df: pd.DataFrame, grp: str, vals: np.ndarray, win: int) -> np.ndarray:
    df["_tmp_v"] = np.asarray(vals, dtype=np.float64)
    res = df.groupby(grp, sort=False)["_tmp_v"].rolling(win, min_periods=1).sum().reset_index(level=0, drop=True).fillna(0.0).to_numpy(np.float64)
    df.drop(columns=["_tmp_v"], inplace=True)
    return res


def _burst60(df: pd.DataFrame, share_arr: np.ndarray, floor_bps: float = 1.0) -> np.ndarray:
    b60 = _grp_lag_roll(df, "c6", share_arr, 60, agg="mean")
    return share_arr / np.maximum(b60, floor_bps)


def compute_130_factors_on_panel(panel_df: pd.DataFrame, zsxq_df: pd.DataFrame, max_dt: str) -> pd.DataFrame:
    """Compute all 130 PIT factors across 7 families on panel_df (strictly causal <= max_dt)."""
    df = panel_df[panel_df["dt"] <= max_dt].copy()
    df.sort_values(["c6", "dt"], kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)
    cal_dates = sorted(df["dt"].unique().tolist())

    ov_exp, ov_posts, intra_exp = parse_zsxq_overnight_and_intraday(zsxq_df, cal_dates, max_dt)

    ov_exp["one"] = 1.0
    ov_exp["w_all"] = ov_exp["wt"]
    for c in [
        "ch_price", "ch_order", "ch_report", "ch_policy", "ch_risk", "ch_review", "ch_bull", "ch_pos",
        "is_focus", "is_single", "has_rmb", "has_pct", "has_price_kw", "has_order_kw", "has_earn_kw",
        "has_tier1", "is_rep", "has_pdf", "has_inst", "has_hype", "has_risk_kw", "is_hard",
        "is_preopen", "is_postclose", "is_nontrade", "is_late_morn", "has_ovs",
    ]:
        ov_exp[f"w_{c}"] = ov_exp[c] * ov_exp["wt"]
    ov_exp["w_nontrade_t1"] = ov_exp["is_nontrade"] * ov_exp["has_tier1"] * ov_exp["wt"]
    ov_exp["w_pre_hard"] = ov_exp["is_preopen"] * ov_exp["is_hard"] * ov_exp["wt"]

    sum_cols = [
        "one", "w_all", "w_ch_price", "w_ch_order", "w_ch_report", "w_ch_policy", "w_ch_risk",
        "w_ch_review", "w_ch_bull", "w_ch_pos", "w_is_focus", "w_is_single",
        "w_has_rmb", "w_has_pct", "w_has_price_kw", "w_has_order_kw", "w_has_earn_kw",
        "w_has_tier1", "w_is_rep", "w_has_pdf", "w_has_inst", "w_has_hype", "w_has_risk_kw",
        "w_is_hard", "w_is_preopen", "w_is_postclose", "w_is_nontrade", "w_is_late_morn",
        "w_has_ovs", "w_nontrade_t1", "w_pre_hard", "ocr_log", "ch_pos", "ch_risk", "ch_policy",
    ]
    z_agg = ov_exp.groupby(["dt", "c6"], as_index=False).agg(
        {**{c: "sum" for c in sum_cols}, "author": "nunique", "txt_len_log": "mean", "wt": "max"}
    ).rename(columns={"author": "_n_auth", "txt_len_log": "_avg_len", "wt": "_max_wt", "one": "_cnt_all", "ch_pos": "_cnt_pos_raw", "ch_risk": "_cnt_risk_raw", "ch_policy": "_cnt_pol_raw"})
    in_agg = intra_exp.groupby(["dt", "c6"], as_index=False)["wt"].sum().rename(columns={"wt": "_w_intra_t1"})

    df = df.merge(z_agg, on=["dt", "c6"], how="left")
    df = df.merge(in_agg, on=["dt", "c6"], how="left")
    for c in [col for col in z_agg.columns if col not in ("dt", "c6")] + ["_w_intra_t1"]:
        df[c] = df[c].fillna(0.0).astype(np.float64)

    F: dict[str, np.ndarray] = {}

    # Family 1: Channel & Burst
    F["f1_01_share_all"] = _to_share_bps(df, "_cnt_all")
    F["f1_02_wshare_all"] = _to_share_bps(df, "w_all")
    F["f1_03_burst60_all"] = _burst60(df, F["f1_01_share_all"])
    F["f1_04_wburst60_all"] = _burst60(df, F["f1_02_wshare_all"])
    F["f1_05_share_price"] = _to_share_bps(df, "w_ch_price")
    F["f1_06_burst60_price"] = _burst60(df, F["f1_05_share_price"])
    F["f1_07_share_order"] = _to_share_bps(df, "w_ch_order")
    F["f1_08_burst60_order"] = _burst60(df, F["f1_07_share_order"])
    F["f1_09_share_report"] = _to_share_bps(df, "w_ch_report")
    F["f1_10_burst60_report"] = _burst60(df, F["f1_09_share_report"])
    F["f1_11_share_policy"] = _to_share_bps(df, "w_ch_policy")
    F["f1_12_burst60_policy"] = _burst60(df, F["f1_11_share_policy"])
    F["f1_13_share_risk"] = _to_share_bps(df, "w_ch_risk")
    F["f1_14_burst60_risk"] = _burst60(df, F["f1_13_share_risk"])
    F["f1_15_share_review"] = _to_share_bps(df, "w_ch_review")

    wsh_pos = _to_share_bps(df, "w_ch_pos")
    sh_pos_raw = _to_share_bps(df, "_cnt_pos_raw")
    F["f1_16_burst60_pos"] = _burst60(df, sh_pos_raw)
    F["f1_17_wburst60_pos"] = _burst60(df, wsh_pos)
    F["f1_18_share_pos_3d"] = _grp_roll_sum(df, "c6", wsh_pos, 3)
    F["f1_19_share_pos_5d"] = _grp_roll_sum(df, "c6", wsh_pos, 5)
    F["f1_20_share_pos_10d"] = _grp_roll_sum(df, "c6", wsh_pos, 10)
    b60_pos_base = _grp_lag_roll(df, "c6", wsh_pos, 60, agg="mean")
    F["f1_21_burst60_3d_pos"] = (F["f1_18_share_pos_3d"] / 3.0) / np.maximum(b60_pos_base, 1.0)
    F["f1_22_share_focus"] = _to_share_bps(df, "w_is_focus")
    F["f1_23_burst60_focus"] = _burst60(df, F["f1_22_share_focus"])
    wsh_bull = _to_share_bps(df, "w_ch_bull")
    F["f1_24_net_bull_minus_risk"] = wsh_bull - F["f1_13_share_risk"]

    # SW2 plate aggregates
    df["_sh_pos3_tmp"] = F["f1_18_share_pos_3d"]
    sw_ok = df["sw2"].notna() & (df["sw2"].astype(str) != "None") & (df["sw2"].astype(str) != "nan")
    sw_day = df[sw_ok].groupby(["dt", "sw2"], as_index=False).agg(
        _sw_pos=("w_ch_pos", "sum"),
        _sw_price=("w_ch_price", "sum"),
        _sw_order=("w_ch_order", "sum"),
        _sw_hard=("w_is_hard", "sum"),
        _sw_pre=("w_is_preopen", "sum"),
        _sw_ovs=("w_has_ovs", "sum"),
        _sw_pos3=("_sh_pos3_tmp", "sum"),
    )
    sw_day.sort_values(["sw2", "dt"], kind="mergesort", inplace=True)
    sw_day.reset_index(drop=True, inplace=True)
    for col_s, out_c in [
        ("_sw_pos", "f1_25_sw2_share_pos"),
        ("_sw_price", "_sw_sh_price"),
        ("_sw_order", "_sw_sh_order"),
        ("_sw_hard", "f2_20_sw2_hard_share"),
        ("_sw_pre", "f3_09_sw2_preopen_share"),
        ("_sw_ovs", "f3_10_sw2_overseas_share"),
    ]:
        sw_day[out_c] = _to_share_bps(sw_day, col_s)
    sw_day["f1_26_sw2_burst60_pos"] = sw_day["f1_25_sw2_share_pos"] / np.maximum(_grp_lag_roll(sw_day, "sw2", sw_day["f1_25_sw2_share_pos"].to_numpy(), 60, "mean"), 5.0)
    sw_day["f1_27_sw2_burst60_price"] = sw_day["_sw_sh_price"] / np.maximum(_grp_lag_roll(sw_day, "sw2", sw_day["_sw_sh_price"].to_numpy(), 60, "mean"), 5.0)
    sw_day["f1_28_sw2_burst60_order"] = sw_day["_sw_sh_order"] / np.maximum(_grp_lag_roll(sw_day, "sw2", sw_day["_sw_sh_order"].to_numpy(), 60, "mean"), 5.0)

    sw_m = df[["dt", "sw2"]].merge(
        sw_day[["dt", "sw2", "f1_25_sw2_share_pos", "f1_26_sw2_burst60_pos", "f1_27_sw2_burst60_price",
                "f1_28_sw2_burst60_order", "f2_20_sw2_hard_share", "f3_09_sw2_preopen_share",
                "f3_10_sw2_overseas_share", "_sw_pos3"]],
        on=["dt", "sw2"], how="left",
    )
    for c in ("f1_25_sw2_share_pos", "f1_26_sw2_burst60_pos", "f1_27_sw2_burst60_price",
              "f1_28_sw2_burst60_order", "f2_20_sw2_hard_share", "f3_09_sw2_preopen_share", "f3_10_sw2_overseas_share"):
        F[c] = sw_m[c].fillna(0.0).to_numpy(np.float64)
    sw_pos3_arr = sw_m["_sw_pos3"].fillna(0.0).to_numpy(np.float64)

    # Family 2: Text Hardness & Numerical Magnitude
    F["f2_01_hard_rmb_share"] = _to_share_bps(df, "w_has_rmb")
    F["f2_02_hard_pct_share"] = _to_share_bps(df, "w_has_pct")
    F["f2_03_price_hike_kw_share"] = _to_share_bps(df, "w_has_price_kw")
    F["f2_04_order_kw_share"] = _to_share_bps(df, "w_has_order_kw")
    F["f2_05_earnings_kw_share"] = _to_share_bps(df, "w_has_earn_kw")
    F["f2_06_tier1_chain_share"] = _to_share_bps(df, "w_has_tier1")
    F["f2_07_tier1_burst60"] = _burst60(df, F["f2_06_tier1_chain_share"])
    F["f2_08_ocr_chars_log"] = df["ocr_log"].to_numpy(np.float64)
    F["f2_09_text_report_share"] = _to_share_bps(df, "w_is_rep")
    F["f2_10_has_pdf_share"] = _to_share_bps(df, "w_has_pdf")
    F["f2_11_research_inst_share"] = _to_share_bps(df, "w_has_inst")
    F["f2_12_vague_hype_share"] = _to_share_bps(df, "w_has_hype")
    wsh_hard = _to_share_bps(df, "w_is_hard")
    cnt_all = df["_cnt_all"].to_numpy(np.float64)
    F["f2_13_solid_to_flaky_ratio"] = np.where(cnt_all > 0, (df["w_is_hard"].to_numpy() + 0.1) / (df["w_has_hype"].to_numpy() + 0.5), 0.0)
    F["f2_14_hard_minus_hype_share"] = wsh_hard - F["f2_12_vague_hype_share"]
    F["f2_15_risk_kw_share"] = _to_share_bps(df, "w_has_risk_kw")
    F["f2_16_author_div"] = df["_n_auth"].to_numpy(np.float64)
    F["f2_17_avg_post_len_log"] = df["_avg_len"].to_numpy(np.float64)
    F["f2_18_max_spec_wt"] = df["_max_wt"].to_numpy(np.float64)
    F["f2_19_single_stock_post"] = _to_share_bps(df, "w_is_single")

    # Family 3: Overseas & Time-Bucket Precision
    F["f3_01_preopen_share"] = _to_share_bps(df, "w_is_preopen")
    F["f3_02_preopen_burst60"] = _burst60(df, F["f3_01_preopen_share"])
    F["f3_03_preopen_ratio"] = np.where(df["w_all"].to_numpy() > 0, df["w_is_preopen"].to_numpy() / np.maximum(df["w_all"].to_numpy(), 1e-6), 0.0)
    F["f3_04_postclose_share"] = _to_share_bps(df, "w_is_postclose")
    F["f3_05_non_tradeday_share"] = _to_share_bps(df, "w_is_nontrade")
    F["f3_06_late_morning_07_0925"] = _to_share_bps(df, "w_is_late_morn")
    F["f3_07_overseas_kw_share"] = _to_share_bps(df, "w_has_ovs")
    F["f3_08_overseas_burst60"] = _burst60(df, F["f3_07_overseas_kw_share"])
    F["f3_11_intraday_t1_share"] = _to_share_bps(df, "_w_intra_t1")
    F["f3_12_overnight_vs_t1_intraday"] = F["f1_02_wshare_all"] / (F["f3_11_intraday_t1_share"] + 1.0)
    F["f3_13_weekend_ferment_x_tier1"] = _to_share_bps(df, "w_nontrade_t1")
    F["f3_14_preopen_x_hard"] = _to_share_bps(df, "w_pre_hard")

    # Family 4: Multi-Wave Reflexivity & Decay Half-Life (purely within-stock causal)
    c6_arr = df["c6"].to_numpy()
    pos_arr = (df["_cnt_pos_raw"].to_numpy() > 0)
    dt_idx = df.groupby("c6", sort=False).cumcount().to_numpy(np.int32)
    dslp = np.full(len(df), 60.0, dtype=np.float64)
    pers = np.zeros(len(df), dtype=np.float64)
    cur_c, last_i, cur_p = None, -999, 0
    for i in range(len(df)):
        if c6_arr[i] != cur_c:
            cur_c, last_i, cur_p = c6_arr[i], -999, 0
        if last_i >= 0:
            dslp[i] = min(60.0, float(dt_idx[i] - last_i))
        if pos_arr[i]:
            last_i = int(dt_idx[i])
            cur_p += 1
        else:
            cur_p = 0
        pers[i] = float(cur_p)

    wave_day = (((df["_cnt_pos_raw"].to_numpy() + df["_cnt_pol_raw"].to_numpy()) > 0) & (df["amt_ratio_20d"].fillna(0.0).to_numpy() >= 1.15) & (df["ret_1d"].fillna(0.0).to_numpy() > 0.0)).astype(np.float64)
    has_pos_f = pos_arr.astype(np.float64)
    F["f4_01_days_since_last_pos"] = dslp
    F["f4_02_first_mention_30d"] = ((dslp >= 30.0) & (F["f1_16_burst60_pos"] >= 2.0)).astype(np.float64)
    F["f4_03_first_mention_10d"] = ((dslp >= 10.0) & (F["f1_17_wburst60_pos"] >= 2.0)).astype(np.float64)
    F["f4_04_waves_5d_prev"] = _grp_lag_roll(df, "c6", wave_day, 5, "sum")
    F["f4_05_waves_10d_prev"] = _grp_lag_roll(df, "c6", wave_day, 10, "sum")
    F["f4_06_pos_days_5d"] = _grp_lag_roll(df, "c6", has_pos_f, 5, "sum")
    F["f4_07_pos_days_10d"] = _grp_lag_roll(df, "c6", has_pos_f, 10, "sum")
    F["f4_08_pos_days_20d"] = _grp_lag_roll(df, "c6", has_pos_f, 20, "sum")
    F["f4_09_repeater_ratio"] = F["f1_18_share_pos_3d"] / (F["f1_20_share_pos_10d"] + 1.0)
    F["f4_10_decay_1d_vs_3d"] = wsh_pos / (F["f1_18_share_pos_3d"] / 3.0 + 0.5)
    F["f4_11_decay_3d_vs_10d"] = (F["f1_18_share_pos_3d"] / 3.0) / (F["f1_20_share_pos_10d"] / 10.0 + 0.5)
    F["f4_12_cat_persistence"] = pers
    F["f4_13_spiral_break_stk"] = (
        ((df["prev_ret_5d"].fillna(0.0).to_numpy() >= 0.15) | (df["prev_ret_10d"].fillna(0.0).to_numpy() >= 0.25))
        & (df["_cnt_pos_raw"].to_numpy() > 0)
        & (
            ((df["prev_amt_ratio_20d"].fillna(0.0).to_numpy() >= 1.4) & ((df["prev_ret_1d"].fillna(0.0).to_numpy() < 0.0) | (df["prev_intraday_ret"].fillna(0.0).to_numpy() < -0.02)))
            | (df["prev_lhb_lasa_buy_pct"].fillna(0.0).to_numpy() >= 18.0)
            | (df["sw2_prev_F_spiral_break_alert"].fillna(0.0).to_numpy() >= 1.0)
        )
    ).astype(np.float64)
    F["f4_14_spiral_break_sw2"] = df["sw2_prev_F_spiral_break_alert"].fillna(0.0).to_numpy(np.float64)
    F["f4_15_sw2_cat_waves_10d"] = df["sw2_prev_F_catalyst_waves_10d"].fillna(0.0).to_numpy(np.float64)
    F["f4_16_sw2_news_to_flow"] = df["sw2_prev_F_news_to_flow_spiral"].fillna(0.0).to_numpy(np.float64)

    # Family 5: Money-First Interactions
    lb = np.log1p(np.maximum(0.0, F["f1_17_wburst60_pos"]))
    amtr = df["prev_amt_ratio_20d"].fillna(1.0).to_numpy(np.float64)
    ret1 = df["prev_ret_1d"].fillna(0.0).to_numpy(np.float64)
    opr = df["open_ret"].fillna(0.0).to_numpy(np.float64)
    lasa = df["prev_lhb_lasa_buy_pct"].fillna(0.0).to_numpy(np.float64)
    reop = df["prev_reopen_cnt"].fillna(0.0).to_numpy(np.float64)
    hh_seal = df["prev_first_seal_hhmm"].fillna(1500.0).to_numpy(np.float64)
    sw2_lb = np.log1p(np.maximum(0.0, F["f1_26_sw2_burst60_pos"]))
    rfmv = df["prev_real_free_mcap_yi"].fillna(0.0).to_numpy(np.float64)

    F["f5_01_wburst_x_amtr"] = lb * np.log1p(np.maximum(0.0, amtr))
    F["f5_02_wburst_x_ret1d"] = lb * ret1
    F["f5_03_burst_x_money_up"] = ((F["f1_16_burst60_pos"] >= 2.0) & (amtr >= 1.2) & (ret1 > 0.0)).astype(np.float64)
    F["f5_04_hard_x_money_up"] = np.log1p(np.maximum(0.0, wsh_hard)) * np.clip(amtr, 0.0, 5.0) * (ret1 > 0.0)
    F["f5_05_burst_x_mild_open"] = lb * np.exp(-((opr - 0.015) / 0.04) ** 2)
    F["f5_06_burst_x_div_open"] = lb * np.maximum(0.0, -opr)
    F["f5_07_burst_x_high_chase"] = lb * np.maximum(0.0, opr - 0.04)
    F["f5_08_burst_x_lhb_inst"] = lb * df["prev_lhb_inst_net_1d_yi"].fillna(0.0).to_numpy(np.float64)
    F["f5_09_burst_x_lhb_youzi"] = lb * df["prev_lhb_youzi_net_yi"].fillna(0.0).to_numpy(np.float64)
    F["f5_10_burst_x_lhb_quant"] = lb * df["prev_lhb_quant_net_yi"].fillna(0.0).to_numpy(np.float64)
    F["f5_11_burst_x_low_lasa"] = lb * (1.0 - np.minimum(lasa, 30.0) / 30.0)
    F["f5_12_burst_x_fund_pm"] = lb * np.log1p(np.maximum(0.0, df["prev_top50_pm_cnt"].fillna(0.0).to_numpy(np.float64)))
    F["f5_13_burst_x_rz_flow"] = lb * df["prev_rzjme_yi"].fillna(0.0).to_numpy(np.float64)
    F["f5_14_burst_x_mkt_bps"] = lb * np.log1p(np.maximum(0.0, df["prev_stk_amt_mkt_bps"].fillna(0.0).to_numpy(np.float64)))
    F["f5_15_burst_x_seal_qual"] = lb * (1.0 / (1.0 + np.maximum(0.0, reop))) * (hh_seal <= 1130.0)
    F["f5_16_burst_x_sw2_flow"] = lb * df["sw2_prev_F_amt_share_2d_chg"].fillna(0.0).to_numpy(np.float64)
    F["f5_17_burst_x_sw2_spread"] = lb * df["sw2_prev_F_up_dn_spread_ratio_2d"].fillna(0.0).to_numpy(np.float64)
    F["f5_18_burst_x_sw2_rel2d"] = lb * df["sw2_prev_F_rel_strength_2d"].fillna(0.0).to_numpy(np.float64)
    F["f5_19_sw2_burst_x_sw2_flow"] = sw2_lb * df["sw2_prev_F_amt_share_2d_chg"].fillna(0.0).to_numpy(np.float64)
    F["f5_20_sw2_burst_x_stk_lead"] = sw2_lb * df["prev_stk_amt_mkt_bps"].fillna(0.0).to_numpy(np.float64)
    F["f5_21_preopen_x_mild_open"] = np.log1p(np.maximum(0.0, F["f3_02_preopen_burst60"])) * ((opr >= -0.02) & (opr <= 0.04))
    F["f5_22_price_hike_x_inst"] = np.log1p(np.maximum(0.0, F["f1_06_burst60_price"])) * np.log1p(np.maximum(0.0, df["prev_fund_cnt"].fillna(0.0).to_numpy(np.float64)))
    F["f5_23_order_x_midcap"] = np.log1p(np.maximum(0.0, F["f1_08_burst60_order"])) * ((rfmv >= 30.0) & (rfmv <= 300.0))

    df["_op_str"] = (df["open_ret"].fillna(-1.0) >= 0.01).astype(np.float64)
    df["_op_cnt"] = (df["open"].fillna(0.0) > 0.0).astype(np.float64)
    sw_n = df.groupby(["dt", "sw2"])["_op_cnt"].transform("sum").to_numpy(np.float64)
    sw_s = df.groupby(["dt", "sw2"])["_op_str"].transform("sum").to_numpy(np.float64)
    sw2_frac_ex = np.where(sw_ok.to_numpy() & (sw_n > 1.0), (sw_s - df["_op_str"].to_numpy()) / np.maximum(sw_n - 1.0, 1.0), 0.0)
    F["f5_24_sw2_morning_breadth_x_z"] = sw2_frac_ex * sw2_lb

    # Family 6: Crowding & Contrarian Veto
    sh3 = F["f1_18_share_pos_3d"]
    rk_3d = pd.Series(sh3, index=df.index).groupby(df["dt"]).rank(pct=True).to_numpy(np.float64)
    rk_3d = np.where(sh3 > 0, rk_3d, 0.0)
    r5 = np.maximum(0.0, df["prev_ret_5d"].fillna(0.0).to_numpy(np.float64))
    r10 = np.maximum(0.0, df["prev_ret_10d"].fillna(0.0).to_numpy(np.float64))
    q90 = pd.Series(sh3, index=df.index)[sh3 > 0].groupby(df.loc[sh3 > 0, "dt"]).quantile(0.90)
    q90_col = df["dt"].map(q90).fillna(1e9).to_numpy(np.float64)

    F["f6_01_crowd_3d_x_rally5"] = rk_3d * r5
    F["f6_02_crowd_3d_x_rally10"] = rk_3d * r10
    F["f6_03_crowd_top10_rally15"] = ((sh3 >= q90_col) & (df["prev_ret_5d"].fillna(0.0).to_numpy() >= 0.15)).astype(np.float64)
    F["f6_04_buzz_shrink_vol"] = lb * (amtr < 1.0)
    F["f6_05_buzz_price_drop"] = lb * np.maximum(0.0, -ret1)
    F["f6_06_buzz_intraday_dump"] = lb * np.maximum(0.0, -df["prev_intraday_ret"].fillna(0.0).to_numpy(np.float64))
    F["f6_07_buzz_lasa_trap"] = np.log1p(np.maximum(0.0, sh3)) * lasa
    F["f6_08_buzz_open_gap_exhaust"] = np.log1p(np.maximum(0.0, sh3)) * np.maximum(0.0, opr)
    F["f6_09_hype_x_rally5"] = np.log1p(np.maximum(0.0, F["f2_12_vague_hype_share"])) * r5
    F["f6_10_risk_x_rally5"] = np.log1p(np.maximum(0.0, df["_cnt_risk_raw"].to_numpy())) * r5
    F["f6_11_sw2_crowd_3d"] = np.log1p(np.maximum(0.0, sw_pos3_arr)) - np.maximum(0.0, df["sw2_prev_F_rel_strength_2d"].fillna(0.0).to_numpy(np.float64)) * 10.0
    F["f6_12_inst_sell_into_buzz"] = lb * np.maximum(0.0, -df["prev_lhb_inst_net_1d_yi"].fillna(0.0).to_numpy(np.float64))
    F["f6_13_quant_sell_into_buzz"] = lb * np.maximum(0.0, -df["prev_lhb_quant_net_yi"].fillna(0.0).to_numpy(np.float64))
    F["f6_14_high_open_no_money"] = ((F["f1_16_burst60_pos"] >= 2.0) & (opr >= 0.03) & (amtr < 1.0)).astype(np.float64)

    # Family 7: Macro / Market-Wide ZSXQ Regime Factors
    mkt_ov = ov_posts.groupby("dt", as_index=False).agg(
        _m_tot=("topic_hash", "count"),
        _m_hard=("is_hard", "sum"),
        _m_hype=("has_hype", "sum"),
        _m_bull=("ch_bull", "sum"),
        _m_risk=("ch_risk", "sum"),
        _m_price=("ch_price", "sum"),
        _m_order=("ch_order", "sum"),
        _m_policy=("ch_policy", "sum"),
        _m_pre=("is_preopen", "sum"),
        _m_ovs=("has_ovs", "sum"),
    )
    mkt_df = pd.DataFrame({"dt": cal_dates}).merge(mkt_ov, on="dt", how="left").fillna(0.0)
    mkt_df.sort_values("dt", inplace=True)
    mtot = np.maximum(mkt_df["_m_tot"].to_numpy(np.float64), 1.0)
    m_base60 = mkt_df["_m_tot"].shift(1).rolling(60, min_periods=1).mean().fillna(mkt_df["_m_tot"].iloc[0] if len(mkt_df) else 1.0)
    mkt_df["f7_01_mkt_ov_volume_z60"] = mkt_df["_m_tot"] / np.maximum(m_base60, 1.0)
    mkt_df["f7_02_mkt_solid_to_flaky"] = (mkt_df["_m_hard"] + 1.0) / (mkt_df["_m_hype"] + 1.0)
    mkt_df["f7_03_mkt_bull_share"] = mkt_df["_m_bull"] / mtot
    r_sh = mkt_df["_m_risk"] / mtot
    mkt_df["f7_04_mkt_risk_spike"] = r_sh / np.maximum(r_sh.shift(1).rolling(20, min_periods=1).mean().fillna(0.05), 0.01)
    mkt_df["f7_05_mkt_price_hike_share"] = mkt_df["_m_price"] / mtot
    mkt_df["f7_06_mkt_order_share"] = mkt_df["_m_order"] / mtot
    p_sh = mkt_df["_m_policy"] / mtot
    mkt_df["f7_07_mkt_policy_spike"] = p_sh / np.maximum(p_sh.shift(1).rolling(20, min_periods=1).mean().fillna(0.05), 0.01)
    mkt_df["f7_08_mkt_preopen_ratio"] = mkt_df["_m_pre"] / mtot
    mkt_df["f7_09_mkt_overseas_share"] = mkt_df["_m_ovs"] / mtot

    b2 = F["f1_16_burst60_pos"] >= 2.0
    mkt_ew_intra = df.groupby("dt")["intraday_ret"].mean()
    burst_intra = df.loc[b2].groupby("dt")["intraday_ret"].mean()
    burst_hit = df.loc[b2].groupby("dt")["intraday_ret"].apply(lambda s: (s > 0).mean())
    mkt_df["_b_hit"] = mkt_df["dt"].map(burst_hit).fillna(0.5)
    mkt_df["_b_ex"] = mkt_df["dt"].map(burst_intra - mkt_ew_intra).fillna(0.0)
    mkt_df["f7_10_mkt_news_hit_rate_3d"] = mkt_df["_b_hit"].shift(1).rolling(3, min_periods=1).mean().fillna(0.5)
    mkt_df["f7_11_mkt_news_hit_rate_5d"] = mkt_df["_b_hit"].shift(1).rolling(5, min_periods=1).mean().fillna(0.5)
    mkt_df["f7_12_mkt_news_ret_3d"] = mkt_df["_b_ex"].shift(1).rolling(3, min_periods=1).mean().fillna(0.0)

    hh_ratio = (mkt_df["_m_hype"] + 1.0) / (mkt_df["_m_hard"] + 1.0)
    mkt_df["f7_13_mkt_hype_to_hard_chg"] = hh_ratio.rolling(3, min_periods=1).mean() - hh_ratio.shift(1).rolling(20, min_periods=1).mean().fillna(hh_ratio.iloc[0])

    top10_sh = pd.Series(F["f1_01_share_all"], index=df.index).groupby(df["dt"]).apply(lambda s: float(np.sort(s.to_numpy())[-10:].sum()) / 10000.0)
    mkt_df["f7_14_mkt_breadth_concentrate"] = mkt_df["dt"].map(top10_sh).fillna(0.0)

    f7_cols = [c for c in FACTOR_NAMES if c.startswith("f7_")]
    m_join = df[["dt"]].merge(mkt_df[["dt"] + f7_cols], on="dt", how="left")
    for c in f7_cols:
        F[c] = m_join[c].fillna(0.0).to_numpy(np.float64)

    drop_tmp = [c for c in df.columns if c.startswith("_")]
    df.drop(columns=drop_tmp, inplace=True)

    f_df = pd.DataFrame(
        {k: np.where(np.isfinite(v), v, 0.0).astype(np.float32) for k, v in F.items()},
        index=df.index,
    )
    out = pd.concat([df, f_df], axis=1)
    return out
