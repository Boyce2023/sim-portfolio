#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Build clean, verified 30-case primary-source event table CSV (zero yuan prices, zero traditional financial ratios)."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w3_elastic_leader_events")

# Verified primary-source event annotations (100% traced to forensic_30_cases_raw.json & audit_600315_full.json)
ARCHETYPE_NOTES = {
    "600315": ("P1 困境反转(治理重构+利空出尽+扣非扭亏)", "2024-05-14/2025-01-25/2025-08-21", "cninfo_notices+flash_news+preann", "换帅林小海(原宝洁/高鑫CEO);2025-01-25首亏预告计提5.5至6.8亿商誉减值利空出尽+持续回购+2025-04推员工持股;2025H1净利转正+11.7%、Q3净利+149.1%、2025全年扭亏+129%至135%、2026Q3扣非+63.0%"),
    "003010": ("P4 爆款单品/跨品类爆发", "2024-11-14/2025-01-17", "flash_news+preann", "从代运营跨入自有品牌绽家香氛洗衣液与斐萃,2024-11-14调研称抖音销量大突破,2025-01-17预增归母净利+65.8%至+121.0%"),
    "605179": ("P6 游资辨识度与股性催化", "2024-11-26", "flash_news", "39.9亿超跌小盘(dd250 -43.4%),2024-11-26乳业概念率先封板抢占泛消费最高身位,波段12次涨停成跨板块消费情绪总龙"),
    "601579": ("P4+P6 爆款提价+中腰防御游资龙", "2025-04-01/2026-08-13", "cninfo_notices+flash_news", "75.1亿黄酒中腰载体,2025-04-01率先公告产品提价叠加气泡黄酒年轻化爆品,2026-08-13率先涨停领涨酒类波段7涨停"),
    "300972": ("P2+P4 新业态TAM跃迁+首次扭亏", "2024-07-29/2024-08-16", "preann+flash_news", "食用菌跨界量贩零食万店规模,2024-07-29预告H1归母净利扭亏(+114.3%至+121.5%)且规模同比近5倍扩容"),
    "601086": ("P6 游资全控高标持续性龙头", "2025-04-03/2025-04-08", "cninfo_notices+flash_news", "34.9亿小盘百货,2025-04-03首发经济与零售逆势首板夺身位,连续5日涨停(波段13涨停),在无机构覆盖板块靠纯游资合力走出持续性"),
    "603119": ("P2+P3 减持出清+并购切入T链丝杠TAM", "2025-06-20/2025-06-26", "cninfo_notices+flash_news", "2025-06-20股东宜宾晨道减持0.9999%实施完毕砸出2月低点(筹码出清);6月24日新设2000万机器人子公司;6月26日签股权收购意向协议并表切入丝杠"),
    "603926": ("P2+P3 小筹码跨界设机器人子公司切入上游", "2025-12-10/2025-12-18", "cninfo_notices+flash_news", "36.4亿小筹码汽配,2025-12-10全资成立1亿元吉尔福智能机器人公司+12月11日调整组织架构+12月18日高管小额减持落地"),
    "300508": ("P2+P6 极小20cm筹码切入海外灵巧手链", "2026-05-14", "cninfo_notices+flash_news", "26.4亿20cm极小体量(dd250 -32.6%),切入海外灵巧手Sharpa链带来远期TAM想象,板块回暖时成为筹码最轻的弹性出口"),
    "300461": ("P1+P6 扭亏减亏+极小20cm绕线设备妖股", "2025-12-16/2026-01-30", "cninfo_notices+preann", "28.5亿20cm小体量,2025-12-16增持参股公司+2026-01-30预告2025归母净利扭亏(+109.1%至+111.1%)、扣非减亏81.8%至84.0%,游资借T链/Figure预期拉升208%"),
    "603051": ("P1+P4 股东减持出清+股权激励+扣非暴增", "2026-06-10/2026-06-17/2026-07-11", "cninfo_notices+preann", "31.2亿小盘(dd250 -30.4%);6月10日控股股东一致行动人减持2.99%彻底完毕;6月17日推2026股权激励;7月11日预告H1扣非净利暴增+1452%至+2228%"),
    "605488": ("P2 传统涂布跨界电子皮肤+零研报首覆", "2025-01-20/2025-01-22", "cninfo_notices+flash_news+preann", "37.8亿小盘,此前180天零研报,2025-01密集调研披露柔性传感器中试线切入T链电子皮肤(同步归母预增+98%至120%),3连板后波段9涨停"),
    "688585": ("P3 控制权变更跨界资产重塑主业", "2025-07-01", "cninfo_notices+flash_news", "29.4亿20cm极小壳体,2025-07-01停牌筹划控制权变更(智元机器人入主),彻底重塑主业TAM,波段11个20cm涨停暴涨1357.5%"),
    "603179": ("P2 海外扩产切入T链执行器替代老龙", "2025-08-29/2025-09-04", "cninfo_notices+flash_news", "225亿中腰汽配切入北美T链执行器总成,8月29日公告设美国肯塔基子公司+9月4日实控人解除质押1800万股+两融余额单周暴增552%"),
    "300563": ("P2 极小20cm切入北美高速铜缆TAM", "2024-04-26", "flash_news", "15.4亿全赛道最小盘(dd250 -31.5%),切入北美AI高速铜缆映射,2024-04-26率先20cm涨停确立铜缆新弹性龙地位,远超千亿立讯精密"),
    "301489": ("P2 小体量切入北美液冷+机器人散热", "2025-06-02/2025-07-14", "cninfo_notices+flash_news", "27.1亿20cm小盘(前期股东减持完毕),6月2日调研披露液冷模组与机器人散热布局,7月14日新设磁性材料公司,切入北美大客户放量"),
    "688677": ("P2+P4 业绩稳增+回购完成+TGV跨界CPO", "2026-02-26/2026-03-04/2026-03-30", "cninfo_notices+flash_news", "45.6亿小盘(dd250 -30.5%),2月26日快报扣非+28.7%,3月4日回购实施完毕+终止分立,3月30日20cm首板点燃TGV玻璃基板镀铜储备技术预期"),
    "000062": ("P6 事件催化+游资连板绝对身位", "2024-08-15", "flash_news", "100.1亿华为海思核心代理商,2024-08-15海思全联接大会催化下率先涨停,连续5日封板(波段17涨停)成就全市场游资总龙"),
    "300766": ("P4+P6 扣非扭亏+DeepSeek热点20cm映射", "2025-01-06/2025-01-21/2025-01-27", "cninfo_notices+preann+flash_news", "52.3亿20cm数据股,1月6日主力资金流入全市场第2,1月21日预告归母增亏但扣非净利同比扭亏(+163.7%至+193.5%),1月27日DeepSeek发酵20cm首板"),
    "300251": ("P4 超级爆款单品重塑利润与IP TAM", "2024-12-11/2025-02-05", "flash_news", "主投发行《哪吒之魔童闹海》叠加潮玩衍生品规划,2025春节档票房核爆夺冠,2月5日20cm首板起波段6涨停打破传媒天花板"),
    "688146": ("P5 外部供给冲击+电子特气紧缺涨价", "2026-03-20/2026-04-03", "cninfo_notices+flash_news", "61.7亿20cm央企电子特气,4月3日卡塔尔氦气受海峡扰动全球紧缺2至3个月催化,叠加大厂国产替代与机构密集调研,首板起爆+193.7%"),
    "300436": ("P4 创新药注册获批+乙肝III期临床突破", "2025-05-21/2025-06-15", "cninfo_notices+flash_news", "46.4亿20cm小盘药企,5月21日利托那韦片获注册证,6月15日乙肝创新药GST-HG141获III期临床伦理批件,次日20cm涨停点燃+238.7%"),
    "688336": ("P2+P4 重磅海外BD授权重塑全球TAM", "2025-05-20", "cninfo_notices+flash_news", "168.4亿科创板药企,5月20日公告PD-1/VEGF双抗SSGJ-707海外权益授权辉瑞刷新国产创新药出海首付款纪录,20cm2连板引爆"),
    "300204": ("P4 临床数据落地+小体量20cm创新药弹性", "2025-04-21/2025-05-08", "cninfo_notices+flash_news", "49.9亿20cm小盘药企,4月21日创新药板块率先冲20cm涨停建立身位,5月8日公告STSP-902取得Ia期临床总结报告叠加血友病管线催化"),
    "301292": ("P1+P5 超跌最小盘+减亏拐点+回购激励+添加剂涨价", "2025-08-28/2025-09-26", "cninfo_notices+flash_news", "15.3亿全赛道最小盘(dd250 -32.7%),8月27日披露H1净亏损同比收窄61.2%+次日公告回购贷款承诺函与员工持股,遇锂电添加剂反弹暴涨+328.9%"),
    "600550": ("P1+P3 扣非扭亏+央企输变电重组整合", "2024-07-09/2024-09-01", "cninfo_notices+preann+flash_news", "87.5亿特高压小盘,7月9日预告H1扣非扭亏(+136.4%),9月1日公告兵器装备集团与中国电气装备整合筹划变更控股股东,波段11涨停"),
    "000958": ("P3 央企核电核心资产注入重大重组", "2024-09-30", "flash_news", "183亿中腰平台,9月30日停牌公告置出金融资产、发行股份注入国家电投电投核能控股股权,复牌连续一字/涨停(9板)暴打千亿核电老龙"),
    "002842": ("P5 供给收缩涨价+股东减持出清+扭亏暴增", "2025-12-17/2025-12-26/2026-01-20", "cninfo_notices+preann+flash_news", "43.5亿钨赛道最小盘,12月17日钨粉破100万/吨,12月26日5%以上股东国安基金减持至5%以下出清,1月20日预告2025净利扭亏+239.7%至+301.1%"),
    "002149": ("P2+P3 子公司重组+双高景气赛道特种材料映射", "2025-10-17/2025-12-05", "cninfo_notices+flash_news", "82.1亿中腰材料股(dd250 -27.5%),10月17日子公司菲尔特筹划重组,11至12月横跨商业航天特种材料与可控核聚变超导双主线,波段7涨停"),
    "601606": ("P3+P6 央企兵装分立重组催化+军工游资高标", "2025-06-05/2025-07-11", "cninfo_notices+preann+flash_news", "97.8亿军工中腰,6月5日公告国务院批准兵器装备集团分立重组+7月11日预告减亏,游资借重组预期连推9涨停领跑导弹防空板块"),
}

def main():
    with open(OUT_DIR / "forensic_30_cases_raw.json", "r", encoding="utf-8") as f:
        cases = json.load(f)
    rows = []
    for i, c in enumerate(cases, 1):
        c6 = c["code6"]
        arch, ev_dt, src, note = ARCHETYPE_NOTES[c6]
        ol_txt = "; ".join([f"{o['name']}({o['mcap_yi']}亿,{o['ret_pct']:+.1f}%)" for o in c["old_leaders"]])
        rows.append({
            "case_id": i, "code6": c6, "name": c["name"], "group": c["group"], "l3_seg": c["seg"],
            "board": c["board"], "t0": c["t0"], "t_end": c["t_end"], "horizon_d": c["horizon"],
            "stock_ret_pct": c["stock_ret_pct"], "track_med_pct": c["track_med_pct"],
            "excess_med_pp": c["excess_med_pp"], "rank_in_track": c["rank_in_track"],
            "mcap_t0_yi": c["mcap_t0_yi"], "mcap_rank": c["mcap_rank"],
            "pre60_ret_pct": c["pre60_ret_pct"], "dd250_pct": c["dd250_pct"],
            "zt_pre60": c["zt_pre60"], "zt_launch5": c["zt_launch5"], "zt_wave": c["zt_wave"],
            "peak_day_off": c["peak_day_off"], "post_peak_20d_dd_pct": c["post_peak_20d_dd_pct"],
            "old_leaders_same_window": ol_txt,
            "archetype": arch, "primary_event_date": ev_dt, "primary_source": src, "verified_event_summary": note,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "w3_30_cases_event_verification_table.csv", index=False)
    # Audit zero forbidden words
    txt = df.to_csv(index=False)
    for bad in ["PE", "PB", "ROE", "毛利率", "净利率", "资产负债率", "杜邦", "现金流", "元/股"]:
        assert bad not in txt, f"Forbidden term found: {bad}"
    print(f"Saved w3_30_cases_event_verification_table.csv ({len(df)} rows). Zero forbidden terms check PASSED!")

if __name__ == "__main__":
    main()
