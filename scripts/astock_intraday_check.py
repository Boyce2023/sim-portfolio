#!/opt/homebrew/bin/python3.13
"""A股盘中1秒异动与竞价核查只读工具 V25.0 (astock_intraday_check.py · 含V23.2三策略分时卖点)

功能（纯标准库，零第三方依赖，纯只读不写盘，耗时约 0.4~0.9 秒）：
  1. 实时拉取腾讯行情（现价、今开涨幅、现涨幅、最高最低、买一卖一封单量、涨跌停硬字段 f[47]/f[48]、换手率、流通市值）
  2. 按沪深交易所精确对标指数硬算「今日」与「明日预演」的 10日100% / 30日200% 严重异动红线、98%线、93%异动提前线：
       - 沪市主板 (60xxxx)   -> 上证A股指数 (sh000002)
       - 科创板   (688/689)  -> 科创50指数   (sh000688)
       - 深市主板 (00xxxx)   -> 深证A股指数 (sz399107)
       - 创业板   (300/301)  -> 创业板综指   (sz399102)
  3. 拉取东财公告接口核查近 10 个交易日内已披露的「股票交易异常波动公告」次数，预警「10日4次同向严重异动」风险
  4. 可选 --strategy 参数输出对应现役 V25.0 七大策略的盘中买点撤单窗与出场盯盘铁律（含 3to4/20cm错杀/2to3 实时 VWAP/5m 告警）：
       - s_3to4 (三进四 V23.2): 09:30至10:30 突破条件单；>=10:00二次炸板破VWAP卖；13:45护利收紧+6.5%/+8.0%；risk7>=1剥离首真阳免死
       - s_1to2 (一进二 V20): 封二板次日暗牌区 ([-6.5%, +2.5%] 且 雪球<4帖 且 封成比<25%或缺失) 豁免 10:30 破分时均价线弱斩
       - s_2to3 (二进三 V23.2): D3未封>=10:30连破4根5m均价先撤；全体>=13:30连破3根5m均价且<=-2%早撤；封板>+9.2% 09:25止盈或13:45+6.5%护利
       - s_pry  (超跌撬板 V2.1 [RETIRED 2026-12-03 已永久退役]): 禁止新开仓，仅保留历史卖出规则只读参考
       - s_20cm (20cm错杀 V23.2): 保留限价止盈与14:55清仓；>=13:15峰值>=+8.0%回撤>=3.5pp且破VWAP触发红色锁盈告警
       - s_4to5 (四进五 V22.0 RD048+E4_DtDefer): 跌停封死顺延 DtDefer + 13:45护利 + 首次真阳免死1次

用法：
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 600838 000678
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 002205 --strategy s_3to4
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 002748 --strategy s_2to3 --json
"""
import os
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import concurrent.futures
import datetime
import json
from pathlib import Path
import re
import ssl
import sys
import time
import urllib.request

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"
try:
    import certifi as _certifi
    SSL_CTX = ssl.create_default_context(cafile=_certifi.where())
except Exception:
    SSL_CTX = ssl.create_default_context()

_NO_PROXY_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    urllib.request.HTTPSHandler(context=SSL_CTX),
)

SYSTEM_VERSION = "V25.0"

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from crawler_policies import CHROME_UA as _CHROME_UA
except Exception:
    _CHROME_UA = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
HEADERS = {"User-Agent": _CHROME_UA}
CACHE_1TO2_PATH = Path(__file__).resolve().parent.parent / "data" / "1to2_premarket_cache.json"


def _lookup_1to2_cache_xq(code: str) -> tuple[int | None, str]:
    if not CACHE_1TO2_PATH.exists():
        return None, ""
    try:
        c1 = json.loads(CACHE_1TO2_PATH.read_text(encoding="utf-8"))
        c6 = bare_code(code)
        for item in c1.get("candidates", []):
            if str(item.get("c6", "")).zfill(6) == c6 and item.get("xq_cnt_pre") is not None:
                return int(item["xq_cnt_pre"]), str(c1.get("d1_date") or "")
    except Exception as exc:
        print(f"[WARN astock_intraday_check] _lookup_1to2_cache_xq({code}) 失败: {type(exc).__name__}: {exc}", file=sys.stderr)
    return None, ""

STRATEGY_INTRADAY_RULES = {
    "s_high": {
        "name": "高标首阴 V5.1",
        "buy_window": "09:26 绿开条件单(今开*1.015)至 11:30 撤单；红开<=+4.5% 直接买",
        "exit_rule": "买日封板次日起预埋93%双异动止盈单，连板首次真阳断板免死1天；买日未封板不挂93%单，次日不板 14:55 清仓",
    },
    "s_3to4": {
        "name": "三进四 V23.2",
        "buy_window": "09:26 突破条件单(max(昨收*1.065, 今开)) 有效窗口收紧为 09:30至10:30，10:30 未触发立即撤单（拦截诱多反抽单）",
        "exit_rule": "买日封板次日起: >=10:00二次炸板(reopen>=2)且破VWAP实时卖；13:45护利收紧为risk7==0破+6.5% / risk7>=1破+8.0%；risk7>=1已剥离14:55/15:00首真阳免死豁免（risk7==0保留1天）；买日未封板收绿或次开<+0.5%于09:25斩",
    },
    "s_1to2": {
        "name": "一进二 V20",
        "buy_window": "周一断层强开 09:25 直买；其余 11:30 前触及点火价买入，11:30 未点火下午撤单",
        "exit_rule": "买日未封板次日<+0.5%于09:25全清；封二板次日(D3)若开盘[-6.5%,+2.5%]且雪球<4帖且D2封成比<25%(或缺失)豁免10:30破均线弱斩，否则10:30未封破均线10:35全卖、14:30后炸板抢跑",
    },
    "s_2to3": {
        "name": "二进三 V23.2",
        "buy_window": "09:25 集合竞价窗口 [-6.5%, +2.5%] 非一字直买",
        "exit_rule": "买日未封死涨停次日>=10:30连破4根5m均价(VWAP)先撤，余至14:55清；全体持仓>=13:30连破3根5m均价且涨幅<=-2.0%早撤；封板极高开>+9.2%非一字09:25止盈，否则13:45摸+8.5%破+6.5%护利+首真阳免死1次",
    },
    "s_pry": {
        "name": "超跌撬板 V2.1 [RETIRED]",
        "buy_window": "[RETIRED 2026-12-03 已永久退役，禁止新开仓]",
        "exit_rule": "[历史只读兼容] 每日09:25全场竞价涨停<5家熔断清仓；T+1放飞涨停(未板且非D0强真阳CLV>=0.70豁免则14:55跌>1.5%清，D0跌停T+1 09:25止损)；强真阳/昨跌停<10家各+3%(封顶18%)；T+2挂dyn_tp+加成，T+3降+5%+加成，T+4降+2%+加成收盘必清",
    },
    "s_20cm": {
        "name": "20cm错杀 V23.2",
        "buy_window": "09:25 集合竞价低开 [-10.0%, -3.0%] 非一字直买（V23.2 含题>=80 入二梯队，76至79仅观察；昨20cm涨停>=16家空仓熔断）",
        "exit_rule": "保留限价止盈(+12%/自适应/+7% inst_dt 含+0.30%穿价)与14:55收盘清仓（D1涨停次起首非涨停日14:55卖; D1深阴禁09:25割持至D2 14:55清）；V23.2新增>=13:15峰值>=+8.0%回撤>=3.5pp且破VWAP立即午后锁盈",
    },
    "s_4to5": {
        "name": "四进五 V22.0",
        "buy_window": "仅V21+P2全空仓时Pos5补位，09:25 甜区 [+2.0%, +7.5%] 非一字直买（门槛114分硬锁>=110分，异动余量>=12%）",
        "exit_rule": "E4_DtDefer规则: ①买入当日未封板仅当收>=开且收>=昨收且次日竞价>=+0.5%留至收盘反包(否则09:25清); ②连板期次日起走13:45摸+8.5%回落破+6.5%/+5.0%护利与首次真阳(收>开且>=昨收)断板免死1次; ③遇跌停封死不可卖(DtDefer)卖单顺延至下一非一字跌停交易日09:25开盘清仓",
    },
    "duli_20cm": {
        "name": "独立20cm 原子共振 V25.0",
        "buy_window": "零梯队最高优：T+1 非一字开盘直接买入（1日机构>=0.5亿 & 万亿归一>=0.50 & 额>=5亿 & best_sub_brk==0 & sc_6pt>=3 & L6b开关ON，按rank_score降序）",
        "exit_rule": "D1(买入当日)若收盘<=D1开盘*-4.0%触发D2_OPEN_EARLY_CUT次日09:25早撤；余持至D4收盘，D4封死20cm涨停延展骑乘至首个非涨停收盘(<=D8，跌停顺延)",
    },
    "duli_5b": {
        "name": "独立五板（深市避函） V25.0",
        "buy_window": "零梯队最高优：对应沪深开关ON且零10日监管/函/停牌/重点监控，次日非一字且高开<=+5.5%买入",
        "exit_rule": "买入次日(D2)至D4盘中触及或越过10日100%严重异动95%止盈线立即止盈(max(今开,95%线+0.01))；否则持至D4收盘清仓(跌停顺延)",
    },
    "duli_kayidong": {
        "name": "独立卡异动 S6.1 (零梯队P0.2)",
        "buy_window": "零梯队P0.2(排独立五板后): T-1成交[1.3T,2.2T)，10cm 3至5连板+前置1至8日波段+sp10(0,12]%+sp30>18%+A1..A4，T+1非一字非跌停且高开<+9.5%竞价直买",
        "exit_rule": "D1早盘<=昨收-5%(09:25)斩仓 + 预挂95%严重异动止盈线(含封涨停即止盈)；买日封死涨停(buy_day_sealed=True)则D1 14:55走ZTBreak_Close(CLOSE_NOT_ZT)，否则D1 14:55=NONE；D2续挂95%止盈且14:55走CLOSE_FORCE强制清仓(跌停顺延)",
    },
    "duli_4b": {
        "name": "独立四板 S6.0 (尾盘14:55 · 主仓第2层末尾 p=15.0)",
        "buy_window": "主仓空仓尾盘14:55自动直买(TAIL_DIRECT)：T-1成交[1.30T,1.85T]且20日量比<=1.15，10cm非ST严格4连板无A1..A4/毒丸，今开<+5%、最高<+9.5%、14:55涨跌(-9.5%,0%)、真实换手>=40%",
        "exit_rule": "T+1起：①遇前11条主仓策略出单则09:25 plan_A无条件让路清仓；②不让路则走QMT自动CLOSE_1345_NOT_ZT，13:45未封涨停直接清仓，封涨停续骑至首个断板日13:45未封清仓(禁用早盘破均线或回撤止盈防洗飞东方海洋类龙头)",
    },
    "s_fangong": {
        "name": "反攻 V23.1",
        "buy_window": "第五梯队空仓补位：仅前1至6策略空仓且无盘中条件单占槽时，T+1 09:30限价min(涨停,今开*1.005)等权买入Top3篮子",
        "exit_rule": "不设盘中提前止损；次日起遇前6策略出票立刻09:25全清让路，否则最晚持有第5交易日15:00收盘清仓(跌停/停牌顺延)",
    },
    "s_abn12": {
        "name": "控异动双引擎 V3 (S4_Pure > C3_A14) S6.0",
        "buy_window": "第2层无条件让路(排20cm让路后，T-1>=1.3T)：S4_Pure(10cm 断1..2d [-3.5%,+3.5%]) > C3_A14(10/20cm 断3..18d [-4%,+2%])",
        "exit_rule": "S4_Pure T+1 / C3_A14 T+2 KeepZT + 93%双异动止盈线；遇前10进攻策略出票 09:25 plan_A 无条件清仓让路（20cm持仓不让路给s_abn12）",
    },
    "s_20cm_l4_v11": {
        "name": "20cm深水 V1.1 (L4) S6.0",
        "buy_window": "09:25 竞价低开 [-10.0%, -3.0%] 非一字（含 S5 Rank1 E02 NO_PROMOTE；昨20cm涨停>=16或3日冰点>=3或SW2>=4B熔断）",
        "exit_rule": "V1.1 4分支 + >=13:15峰值>=+8.0%回撤>=3.5pp破VWAP锁盈 + 14:55未封涨停清仓(20cm跌停顺延)",
    },
    "s_20cm_l2_inst": {
        "name": "20cm早盘真公募 (L2) S6.0",
        "buy_window": "09:25 非一字竞价直买（昨20cm首板机构>=0.8亿 + 4Y Top50 PM/公募 + ZSXQ60 + C2拥挤校验）",
        "exit_rule": "T+1 KeepZT；S6.0 L2_M30: D0未封涨停次日竞价<=-3.0%于09:30立刻斩仓；封涨停续骑至次日非涨停14:55清仓",
    },
    "s_20cm_l1_lowopen": {
        "name": "20cm早盘低开 (L1) S6.0",
        "buy_window": "09:25 非一字竞价直买（低开/跟随双核 + KPL题材连续度 + 10cm一字虹吸避险 + SW2<4B）",
        "exit_rule": "T+1 KeepZT；若今开落入[-10%,-3%]切 V1.1 4分支，其余 T+1 14:55未封涨停清仓",
    },
    "manual_astock2_park": {
        "name": "单账户停泊仓 (astock2/手工让位)",
        "buy_window": "非短线买单；仅在短线主仓空仓时作为资金停泊位持有，默认全天不动",
        "exit_rule": "09:25遇高顺位短线出单自动让路(屏蔽周一s_1to2直买/s_fangong/s_duli_20cm；昨涨停PrevZT保护不让路)；遇s_1to2突破单仅触价瞬间(warn=0.0%)急卖换仓，遇s_3to4/s_high突破单距触价<=1.0%急卖换仓；14:54遇独立四板且T+1可卖且非昨涨停则FORCE_1454_SWAP尾盘联动换仓",
    },
}


def compute_5m_intraday_metrics(
    bars_5m: list[dict] | None,
    live_day_fmt: str = "",
    zt_price: float = 0.0,
    fallback_vwap: float = 0.0,
) -> dict:
    """从新浪5分钟K线计算当日分时VWAP、二次炸板次数与连续破VWAP根数（对齐v25 5m口径）。"""
    bars = list(bars_5m or [])
    if live_day_fmt:
        day_bars = [b for b in bars if str(b.get("day", "")).startswith(live_day_fmt)]
    else:
        day_bars = bars
    day_bars.sort(key=lambda b: str(b.get("day", "")))
    cum_vol = 0.0
    cum_amt = 0.0
    was_sealed = False
    reopen_cnt = 0
    vwap_streak = 0
    last_vwap = float(fallback_vwap or 0.0)
    for b in day_bars:
        cl = float(b.get("close") or 0.0)
        vol = float(b.get("volume") or 0.0)
        amt = float(b.get("amount") or 0.0)
        if vol > 0.0 and amt > 0.0:
            cum_vol += vol
            cum_amt += amt
            last_vwap = cum_amt / cum_vol
        elif vol > 0.0 and cl > 0.0:
            cum_vol += vol
            cum_amt += vol * cl
            last_vwap = cum_amt / cum_vol
        is_zt_b = bool(zt_price > 0.0 and cl >= zt_price - 0.005)
        if was_sealed and (not is_zt_b):
            reopen_cnt += 1
        was_sealed = is_zt_b
        if (not is_zt_b) and last_vwap > 0.0 and cl > 0.0 and cl < last_vwap - 1e-6:
            vwap_streak += 1
        else:
            vwap_streak = 0
    return {
        "reopen_cnt": reopen_cnt,
        "vwap_streak": vwap_streak,
        "vwap_5m": round(last_vwap, 4) if last_vwap > 0.0 else 0.0,
        "bars_today": len(day_bars),
    }


def _resolve_vwap(quote: dict, vwap: float | None, prev_c: float, now_p: float, bars_5m: list[dict] | None = None) -> float:
    if vwap is not None and float(vwap) > 0.0:
        cand = float(vwap)
    elif float(quote.get("vwap") or 0.0) > 0.0:
        cand = float(quote["vwap"])
    elif bars_5m:
        raw_t = str(quote.get("raw_time") or "")
        ld = f"{raw_t[:4]}-{raw_t[4:6]}-{raw_t[6:8]}" if len(raw_t) >= 8 and raw_t[:8].isdigit() else ""
        zt_p = float(quote.get("zt_price") or 0.0)
        cand = float(compute_5m_intraday_metrics(bars_5m, ld, zt_p).get("vwap_5m") or 0.0)
    else:
        cand = 0.0
    if cand <= 0.0 or now_p <= 0.0:
        return 0.0
    if not (0.65 * now_p <= cand <= 1.35 * now_p):
        return 0.0
    if prev_c > 0.0:
        code_s = str(quote.get("code") or "")
        lim = 0.30 if code_s.startswith(("43", "83", "87", "92")) else (0.20 if code_s.startswith(("30", "68")) else 0.10)
        if not (prev_c * (1.0 - lim) * 0.99 <= cand <= prev_c * (1.0 + lim) * 1.01):
            return 0.0
    return cand


def build_strategy_intraday_hint(
    strategy_id: str,
    quote: dict,
    xq_cnt: int | None = None,
    d2_seal_ratio: float | None = None,
    sealed_board: bool | None = None,
    risk7_cnt: int | None = None,
    hold_day: int | None = None,
    reopen_cnt: int | None = None,
    vwap_streak: int | None = None,
    vwap: float | None = None,
    now_hm: int | None = None,
    bars_5m: list[dict] | None = None,
    p95_line: float | None = None,
    buy_date: str | None = None,
    p93_line: float | None = None,
) -> list[str]:
    """根据策略ID与实时报价生成盘中盯盘与撤单提醒（含 S6.0 策略与 V23.2 三策略隔离卖点告警）。"""
    sid_raw = strategy_id.strip().lower()
    alias_map = {
        "s_20cm_deepopen": "s_20cm",
        "20cm": "s_20cm",
        "20cm错杀": "s_20cm",
        "l4": "s_20cm_l4_v11",
        "l4_v11": "s_20cm_l4_v11",
        "20cm_l4_v11": "s_20cm_l4_v11",
        "l2": "s_20cm_l2_inst",
        "l2_inst": "s_20cm_l2_inst",
        "20cm_l2_inst": "s_20cm_l2_inst",
        "l1": "s_20cm_l1_lowopen",
        "l1_lowopen": "s_20cm_l1_lowopen",
        "20cm_l1_lowopen": "s_20cm_l1_lowopen",
        "abn12": "s_abn12",
        "s4_pure": "s_abn12",
        "c3_a14": "s_abn12",
        "控异动": "s_abn12",
        "4to5": "s_4to5",
        "3to4": "s_3to4",
        "2to3": "s_2to3",
        "1to2": "s_1to2",
        "high": "s_high",
        "pry": "s_pry",
        "s_duli_20cm": "duli_20cm",
        "duli20cm": "duli_20cm",
        "独立20cm": "duli_20cm",
        "s_duli_5b": "duli_5b",
        "s_5ban": "duli_5b",
        "duli5b": "duli_5b",
        "独立五板": "duli_5b",
        "s_duli_kayidong": "duli_kayidong",
        "duli_kayidong": "duli_kayidong",
        "kayidong": "duli_kayidong",
        "独立卡异动": "duli_kayidong",
        "s_duli_4b": "duli_4b",
        "duli4b": "duli_4b",
        "独立四板": "duli_4b",
        "fangong": "s_fangong",
        "反攻": "s_fangong",
        "manual_astock2_park": "manual_astock2_park",
        "manual_park": "manual_astock2_park",
        "astock2_park": "manual_astock2_park",
        "停泊": "manual_astock2_park",
        "手工停泊": "manual_astock2_park",
    }
    sid = alias_map.get(sid_raw, sid_raw)
    targets = list(STRATEGY_INTRADAY_RULES.keys()) if sid == "all" else ([sid] if sid in STRATEGY_INTRADAY_RULES else [])
    if not targets:
        return []

    code_s = bare_code(str(quote.get("code") or ""))
    is_30cm_q = code_s.startswith(("43", "83", "87", "92"))
    is_20cm_q = code_s.startswith(("30", "68"))
    lim_r = 0.30 if is_30cm_q else (0.20 if is_20cm_q else 0.10)
    zt_tol = 0.011 if (is_20cm_q or is_30cm_q) else 0.005
    op_pct = float(quote.get("open_pct", 0.0)) / 100.0
    prev_c = float(quote.get("prev_close", 0.0))
    now_p = float(quote.get("now", 0.0))
    raw_open_p = float(quote.get("open", 0.0))
    open_p = raw_open_p or now_p
    is_suspended = bool(raw_open_p <= 0.0 and float(quote.get("volume", 1.0)) <= 0.0 and int(quote.get("bid1_vol") or 0) == 0 and int(quote.get("ask1_vol") or 0) == 0)
    zt_p = float(quote.get("zt_price", 0.0)) or (round(prev_c * (1.0 + lim_r), 2) if prev_c > 0 else 999.0)
    dt_p = float(quote.get("dt_price", 0.0)) or (round(prev_c * (1.0 - lim_r), 2) if prev_c > 0 else 0.0)
    is_yz = bool((not is_suspended) and raw_open_p > 0.0 and open_p >= zt_p - zt_tol and quote.get("bid1_vol", 0) > 0 and quote.get("ask1_vol", 0) == 0)
    is_zt_now = bool((not is_suspended) and zt_p > 0.0 and now_p >= zt_p - zt_tol and int(quote.get("ask1_vol") or 0) == 0)
    is_dt_locked = bool((not is_suspended) and dt_p > 0.0 and now_p <= dt_p + zt_tol and int(quote.get("bid1_vol") or 0) == 0 and int(quote.get("ask1_vol") or 0) > 0)

    hints: list[str] = []
    high_p = float(quote.get("high", 0.0)) or now_p
    low_p = float(quote.get("low", 0.0)) or now_p
    eff_hm = int(now_hm) if now_hm is not None else (datetime.datetime.now().hour * 100 + datetime.datetime.now().minute)
    vwap_p = _resolve_vwap(quote, vwap, prev_c, now_p, bars_5m=bars_5m)

    raw_t = str(quote.get("raw_time") or "")
    live_day_fmt = f"{raw_t[:4]}-{raw_t[4:6]}-{raw_t[6:8]}" if len(raw_t) >= 8 and raw_t[:8].isdigit() else ""
    m5 = compute_5m_intraday_metrics(bars_5m, live_day_fmt, zt_p, fallback_vwap=vwap_p) if bars_5m else {}
    eff_reopen = int(reopen_cnt) if reopen_cnt is not None else int(quote.get("reopen_cnt", m5.get("reopen_cnt", 0)) or 0)
    eff_streak = int(vwap_streak) if vwap_streak is not None else int(quote.get("vwap_streak", m5.get("vwap_streak", 0)) or 0)
    eff_hold_day = 1 if hold_day is None else int(hold_day)

    for k in targets:
        rule = STRATEGY_INTRADAY_RULES[k]
        if k == "s_3to4":
            trig_px = max(round(prev_c * 1.065, 2), round(open_p, 2)) if prev_c > 0 else 0.0
            p85 = round(prev_c * 1.085, 2) if prev_c > 0 else 0.0
            p80 = round(prev_c * 1.080, 2) if prev_c > 0 else 0.0
            p65 = round(prev_c * 1.065, 2) if prev_c > 0 else 0.0
            if (not is_zt_now) and (not is_dt_locked) and eff_reopen >= 2 and vwap_p > 0.0 and now_p < vwap_p - 1e-6:
                if eff_hm >= 1000:
                    hints.append(
                        f"🚨[V23.2 三进四 二次炸板破均价卖出] >=10:00开板{eff_reopen}次且现价{now_p:.2f}<VWAP({vwap_p:.2f}) -> 立即卖出！"
                    )
                else:
                    hints.append(
                        f"⏳[V23.2 三进四 10:00前二次炸板观察] 已开板{eff_reopen}次且现价{now_p:.2f}<VWAP({vwap_p:.2f})，待10:00后触发"
                    )
            armed_85 = (prev_c > 0.0) and (high_p >= p85 - 1e-6)
            if (not is_zt_now) and (not is_dt_locked) and armed_85:
                if risk7_cnt is not None and risk7_cnt >= 1:
                    if eff_hm >= 1345 and now_p <= p80:
                        hints.append(
                            f"🚨[V23.2 三进四 13:45高风护利触发] risk7={risk7_cnt}>=1，摸+8.5%({p85:.2f})回落破+8.0%({p80:.2f})未封板 -> 立即锁利！"
                        )
                    elif eff_hm < 1345 and now_p <= p80:
                        hints.append(
                            f"⏳[V23.2 三进四 13:45前高风护利预备] risk7={risk7_cnt}>=1，已摸+8.5%且现价<={p80:.2f}(+8.0%)，待13:45校验"
                        )
                elif risk7_cnt == 0:
                    if eff_hm >= 1345 and now_p <= p65:
                        hints.append(
                            f"🚨[V23.2 三进四 13:45低风护利触发] risk7=0，摸+8.5%({p85:.2f})回落破+6.5%({p65:.2f})未封板 -> 立即锁利！"
                        )
                    elif eff_hm < 1345 and now_p <= p65:
                        hints.append(
                            f"⏳[V23.2 三进四 13:45前低风护利预备] risk7=0，已摸+8.5%且现价<={p65:.2f}(+6.5%)，待13:45校验"
                        )
                else:
                    if eff_hm >= 1345 and now_p <= p65:
                        hints.append(
                            f"🚨[V23.2 三进四 13:45护利触发] 摸+8.5%({p85:.2f})回落破+6.5%({p65:.2f})未封板 -> 立即锁利！"
                        )
                    elif eff_hm >= 1345 and now_p <= p80:
                        hints.append(
                            f"⚠️[V23.2 三进四 13:45高风警戒] 摸+8.5%({p85:.2f})已跌破+8.0%({p80:.2f})，若risk7>=1立即锁利(risk7=0底线+6.5%={p65:.2f})"
                        )
            if risk7_cnt is not None and risk7_cnt >= 1:
                hints.append(
                    f"⚠️[V23.2 三进四 risk7={risk7_cnt}>=1 已剥离 14:55/15:00 首真阳免死豁免] 收盘未封涨停必须清仓！"
                )
            vw_s = f"{vwap_p:.2f}" if vwap_p > 0.0 else "暂无"
            r7_s = f"risk7={risk7_cnt}" if risk7_cnt is not None else "risk7未传"
            _t34_pct = (trig_px / prev_c - 1.0) * 100.0 if prev_c > 0 else 0.0
            hints.append(
                f"[s_3to4 三进四 V23.2] 触发涨幅 {_t34_pct:+.2f}% | 撤单窗 09:30至10:30 | reopen={eff_reopen} ({r7_s}) | "
                f"13:45护利: 摸+8.5%破+6.5%(risk7=0)或+8.0%(risk7>=1并剥离14:55/15:00首真阳免死豁免)"
            )
        elif k == "s_1to2":
            eff_xq, xq_src = xq_cnt, "命令行"
            if eff_xq is None:
                c_xq, c_dt = _lookup_1to2_cache_xq(str(quote.get("code", "")))
                if c_xq is not None:
                    eff_xq = c_xq
                    xq_src = f"1to2缓存@{c_dt}"
            if is_suspended or raw_open_p <= 0.0:
                m1_msg = "今日停牌或未开盘(open<=0)，跳过 M1 暗牌区校验"
            else:
                in_dark_op = (-0.065 <= op_pct <= 0.025)
                xq_ok = (eff_xq is not None and eff_xq < 4)
                sr_ok = (d2_seal_ratio is None or d2_seal_ratio < 0.25)
                if in_dark_op and xq_ok and sr_ok:
                    m1_msg = f"触发 M1 暗牌区豁免（今开{op_pct*100:+.2f}%在[-6.5%,+2.5%] & 雪球{eff_xq}帖[{xq_src}]<4 & 封成比达标）-> 今日 10:30 破分时均线免弱斩，拿至收盘/连板"
                elif in_dark_op:
                    xq_hint = f"雪球{eff_xq}帖[{xq_src}]" if eff_xq is not None else "确认D1~D3雪球<4帖"
                    m1_msg = f"今开{op_pct*100:+.2f}%落入[-6.5%,+2.5%]（{xq_hint}），须同时满足雪球<4帖且D2封成比<25%(或缺失)方豁免 10:30 破均线弱斩"
                else:
                    m1_msg = "若为封二板次日且不在暗牌豁免区，10:30 未封且破分时均价线则 10:35 全卖，14:30 后炸板抢跑"
            hints.append(f"[s_1to2 一进二 S5.0] {m1_msg}")
            if buy_date:
                try:
                    import s5_regime_engine as _s5_eng
                    _c6_12 = str(quote.get("code", "")).split(".")[0][-6:].zfill(6)
                    _bd_norm = _s5_eng._norm_date(str(buy_date), "buy_date")
                    _cal = _s5_eng._get_sfc_calendar_cached()
                    _prev_days = [d for d in _cal if d < _bd_norm]
                    if not _prev_days:
                        raise ValueError(f"SFC_PQ无早于buy_date={_bd_norm}的交易日")
                    _bsd_12 = _prev_days[-1]
                    _s1c_chk = _s5_eng.check_s5_1to2_s1c_flag(_c6_12, _bd_norm, _bsd_12, check_date=live_day_fmt or None)
                    if _s1c_chk.get("s1c_watch_active"):
                        if eff_hm >= 935 and (not is_zt_now) and (not is_dt_locked):
                            hints.append(f"🚨[S5.0 一进二 S1c 09:35弱退触发] {_s1c_chk.get('action_hint', '')}")
                        elif eff_hm < 935:
                            hints.append(f"⏳[S5.0 一进二 S1c 09:35预警] {_s1c_chk.get('action_hint', '')}")
                except Exception as exc:
                    print(f"[WARN astock_intraday_check] S1c 09:35弱退校验失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        elif k == "s_2to3":
            p92 = round(prev_c * 1.092, 2) if prev_c > 0 else 0.0
            p85 = round(prev_c * 1.085, 2) if prev_c > 0 else 0.0
            p65 = round(prev_c * 1.065, 2) if prev_c > 0 else 0.0
            cur_pct_23 = ((now_p / prev_c - 1.0) * 100.0) if (prev_c > 0.0 and now_p > 0.0) else float(quote.get("pct", 0.0))
            guard_cond = (prev_c > 0) and (high_p >= p85) and (now_p <= p65) and (not is_zt_now)
            guard_alert = guard_cond and (eff_hm >= 1345)
            guard_pre1345 = guard_cond and (eff_hm < 1345)

            if (sealed_board is False) and (eff_hold_day == 1) and (not is_zt_now) and (not is_dt_locked):
                if eff_hm >= 1030 and eff_streak >= 4 and (vwap_p <= 0.0 or now_p < vwap_p - 1e-6):
                    vw_disp = f"{vwap_p:.2f}" if vwap_p > 0.0 else "VWAP"
                    hints.append(
                        f"🚨[V23.2 二进三 未封涨停10:30连破均价先撤] 买日未封死且连续{eff_streak}根5m破均价({now_p:.2f}<{vw_disp}) -> 立即先撤！"
                    )
                elif eff_hm < 1030 and eff_streak >= 4 and (vwap_p <= 0.0 or now_p < vwap_p - 1e-6):
                    hints.append(
                        f"⏳[V23.2 二进三 10:30前连破均价观察] 买日未封死已连破{eff_streak}根5m均价，待10:30校验"
                    )

            if (not is_zt_now) and (not is_dt_locked) and eff_hm >= 1330 and eff_streak >= 3 and cur_pct_23 <= -2.0 + 1e-6:
                if vwap_p <= 0.0 or now_p < vwap_p - 1e-6:
                    vw_disp = f"{vwap_p:.2f}" if vwap_p > 0.0 else "VWAP"
                    hints.append(
                        f"🚨[V23.2 二进三 午后走弱连破均价早撤] >=13:30连续{eff_streak}根5m破均价({now_p:.2f}<{vw_disp})且涨幅{cur_pct_23:+.2f}%<=-2.0% -> 提前撤离！"
                    )

            if sealed_board is True:
                if op_pct > 0.092 and not is_yz:
                    s23_msg = f"⚠️触发 V23.2 极高开止盈（今开{op_pct*100:+.2f}% > +9.2% 且非一字）-> 09:25 止盈兑现！"
                elif guard_alert:
                    s23_msg = f"🚨已触及 V23.2 13:45 +6.5%护利线（最高{high_p:.2f}>=+8.5%且现价{now_p:.2f}<=+6.5% {p65:.2f}元未封板）-> 午后立即锁利！"
                elif guard_pre1345:
                    s23_msg = f"⏳早盘/午盘前已摸+8.5%({p85:.2f})且现价<=+6.5%({p65:.2f})，未到13:45暂不触发护利，待13:45校验"
                else:
                    s23_msg = f"封三板次日未触>+9.2%非一字止盈 -> 走 13:45 摸+8.5%({p85:.2f})破+6.5%({p65:.2f})护利 + 真阳免死1次；全体>=13:30连破3根5m均价且<=-2%早撤"
            elif sealed_board is False:
                s23_msg = f"未封三板次日(hold_day={eff_hold_day}, 5m破均连根={eff_streak}) -> >=10:30连破4根5m均价先撤，余拿过早盘至14:55/15:00清（>=13:30连破3根且<=-2%早撤）"
            else:
                if guard_alert:
                    s23_msg = f"🚨盘中已摸+8.5%({p85:.2f})回落破+6.5%({p65:.2f})报警线(13:45后连板期触发锁利) | {rule['exit_rule']}"
                elif guard_pre1345:
                    s23_msg = f"⏳盘中已摸+8.5%({p85:.2f})回落<=+6.5%({p65:.2f})，13:45前不触发护利，待13:45校验 | {rule['exit_rule']}"
                else:
                    s23_msg = f"{rule['exit_rule']} | 精准线: +9.2%({p92:.2f}) / +8.5%({p85:.2f}) / +6.5%护利({p65:.2f}) | 5m破均连根={eff_streak}"
            hints.append(f"[s_2to3 二进三 V23.2] {s23_msg}")
        elif k == "s_pry":
            clv = (now_p - low_p) / (high_p - low_p) if (high_p > low_p > 0) else 0.5
            weak_cut_px = round(prev_c * 0.985, 2) if prev_c > 0 else 0.0
            hints.append(
                f"[s_pry 超跌撬板 V2.1 [RETIRED]] 实时CLV={clv:.3f}(收阳且>=0.70激活+3%兼免T+1弱斩) | "
                f"14:55跌1.5%弱斩线={weak_cut_px:.2f}元 | 离场: {rule['exit_rule']}"
            )
        elif k in ("s_20cm", "s_20cm_l4_v11"):
            d1_body = (now_p / open_p - 1.0) if (open_p > 0 and now_p > 0) else 0.0
            clv20 = (now_p - low_p) / (high_p - low_p) if (high_p > low_p > 0) else 0.5
            p12_t = round(prev_c * 1.12, 2) if prev_c > 0 else 0.0
            p12_buf = round(min(p12_t * 1.003, zt_p - 0.01), 2) if (prev_c > 0 and zt_p > 0) else 0.0
            p07_t = round(prev_c * 1.07, 2) if prev_c > 0 else 0.0
            p07_buf = round(min(p07_t * 1.003, zt_p - 0.01), 2) if (prev_c > 0 and zt_p > 0) else 0.0
            adp_r = min(0.15, max(0.06, 1.5 * abs(op_pct)))
            p_adp = round(prev_c * (1.0 + adp_r), 2) if prev_c > 0 else 0.0
            p_adp_buf = round(min(p_adp * 1.003, zt_p - 0.01), 2) if (prev_c > 0 and zt_p > 0) else 0.0

            day_pk_pct = ((high_p / prev_c - 1.0) * 100.0) if (prev_c > 0.0 and high_p > 0.0) else 0.0
            cur_pct_20 = ((now_p / prev_c - 1.0) * 100.0) if (prev_c > 0.0 and now_p > 0.0) else float(quote.get("pct", 0.0))
            dd_pp = day_pk_pct - cur_pct_20
            trail_cond = (
                (prev_c > 0.0)
                and (not is_zt_now)
                and (not is_dt_locked)
                and (day_pk_pct >= 8.0 - 1e-6)
                and (dd_pp >= 3.5 - 1e-6)
                and (vwap_p > 0.0)
                and (now_p < vwap_p - 1e-6)
            )
            hdr_20 = "[s_20cm_l4_v11 20cm深水V1.1 S6.0]" if k == "s_20cm_l4_v11" else "[s_20cm_deepopen 20cm错杀 V23.2]"
            if trail_cond and eff_hm >= 1315:
                hints.append(
                    f"🚨[V23.2 20cm错杀 午后高点回撤破均价锁盈] 日内峰值+{day_pk_pct:.2f}%(>=+8.0%) 回撤{dd_pp:.2f}pp(>=3.5pp) 且现价{now_p:.2f}<VWAP({vwap_p:.2f}) -> 立即卖出锁盈！（优先于14:55清仓；若先前已触限价止盈则以高价限价止盈为先）"
                )
            elif trail_cond and eff_hm < 1315:
                hints.append(
                    f"⏳[V23.2 20cm错杀 13:15前峰值回撤观察] 峰值+{day_pk_pct:.2f}% 回撤{dd_pp:.2f}pp 且现价{now_p:.2f}<VWAP({vwap_p:.2f})，未到13:15不触发午后锁盈"
                )

            if is_zt_now or (zt_p > 0.0 and now_p >= zt_p - 0.011):
                b_hint = f"分支①涨停续骑({zt_p:.2f}元) -> 次日起首个非涨停日14:55收盘卖(20cm跌停顺延)"
            elif d1_body <= -0.05 or (dt_p > 0 and now_p <= dt_p + 0.011):
                b_hint = f"分支④深阴/跌停(实体{d1_body*100:+.2f}%) -> 严禁D2 09:25恐慌斩，持至D2 14:55收盘清仓(跌停顺延)"
            elif d1_body >= 0.06 and clv20 >= 0.65:
                b_hint = f"分支②强真阳(实体{d1_body*100:+.2f}%,CLV={clv20:.2f}) -> D2挂限价止盈+12%={p12_t:.2f}(+0.30%穿价{p12_buf:.2f})，否则14:55收盘清（inst_dt压紧+7%={p07_t:.2f}穿价{p07_buf:.2f}且禁D3）"
            else:
                b_hint = f"分支③温和震荡(实体{d1_body*100:+.2f}%) -> 限价止盈参考: 强真阳+12%={p12_t:.2f}(穿价{p12_buf:.2f}) / inst_dt+7%={p07_t:.2f}(穿价{p07_buf:.2f}) / 自适应+{adp_r*100:.1f}%={p_adp:.2f}(穿价{p_adp_buf:.2f})，不成则14:55收盘清"
            vw_s20 = f"{vwap_p:.2f}" if vwap_p > 0.0 else "暂无"
            hints.append(
                f"{hdr_20} {b_hint} | 午后锁盈监控(>=13:15峰值>=+8.0%回撤>=3.5pp破VWAP={vw_s20} | 当前峰+{day_pk_pct:.2f}%/回撤{dd_pp:.2f}pp) | 14:55收盘未成止盈则清仓 | inst_dt(机构净卖>2000万/20cm跌停>=3/10cm跌停>=20)压紧+7%并禁D3"
            )
        elif k == "s_20cm_l2_inst":
            cut_m30_px = round(prev_c * 0.97, 2) if prev_c > 0 else 0.0
            if is_suspended:
                hints.append("[s_20cm_l2_inst 20cm早盘真公募 S6.0] 今日停牌零成交，顺延观察")
            elif (sealed_board is False) and raw_open_p > 0.0 and op_pct <= -0.03 + 1e-6 and (not is_zt_now):
                hints.append(
                    f"🚨[S6.0 L2_M30 D0未封弱开09:30斩仓] D0未封涨停且今开{op_pct*100:+.2f}%<=-3.0%({cut_m30_px:.2f}元) -> 09:30立刻斩仓！"
                )
            elif is_zt_now or (zt_p > 0.0 and now_p >= zt_p - 0.011):
                hints.append(f"[s_20cm_l2_inst 20cm早盘真公募 S6.0] 封死涨停({zt_p:.2f}元) KeepZT 续骑，次日非涨停14:55清仓")
            elif is_dt_locked:
                hints.append(f"🚨[s_20cm_l2_inst 跌停顺延] 跌停封死({dt_p:.2f}元)，顺延至下一非一字跌停开盘清仓")
            else:
                hints.append(
                    f"[s_20cm_l2_inst 20cm早盘真公募 S6.0] L2_M30斩仓线-3.0%={cut_m30_px:.2f}元(D0未封且次开<=-3%于09:30立刻斩) | 否则 KeepZT 14:55未封涨停清仓"
                )
        elif k == "s_20cm_l1_lowopen":
            if is_suspended:
                hints.append("[s_20cm_l1_lowopen 20cm早盘低开 S6.0] 今日停牌零成交，顺延观察")
            elif is_zt_now or (zt_p > 0.0 and now_p >= zt_p - 0.011):
                hints.append(f"[s_20cm_l1_lowopen 20cm早盘低开 S6.0] 封死涨停({zt_p:.2f}元) KeepZT 续骑，次日非涨停14:55清仓")
            elif is_dt_locked:
                hints.append(f"🚨[s_20cm_l1_lowopen 跌停顺延] 跌停封死({dt_p:.2f}元)，顺延至下一非一字跌停开盘清仓")
            else:
                hints.append(
                    "[s_20cm_l1_lowopen 20cm早盘低开 S6.0] 标准 T+1 KeepZT：14:55 未封涨停收盘清仓（请核对买入日开盘是否落入[-10%,-3%]深水区：若买入日深水开盘则走 V1.1 4分支 + >=13:15峰值>=+8%回撤3.5pp破VWAP锁盈）"
                )
        elif k == "s_4to5":
            p85 = round(prev_c * 1.085, 2) if prev_c > 0 else 0.0
            p65 = round(prev_c * 1.065, 2) if prev_c > 0 else 0.0
            p50 = round(prev_c * 1.050, 2) if prev_c > 0 else 0.0
            p05 = round(prev_c * 1.005, 2) if prev_c > 0 else 0.0
            is_true_yang = bool(now_p > open_p and now_p >= prev_c)
            guard_hit = (prev_c > 0) and (high_p >= p85) and (now_p <= p65) and (not is_zt_now)
            if is_dt_locked:
                s45_msg = f"🚨【DtDefer 跌停不可卖顺延】当前跌停封死({dt_p:.2f}元)无法成交，卖单顺延至下一非一字跌停交易日09:25开盘清仓！"
            elif is_zt_now:
                s45_msg = f"涨停封板中({zt_p:.2f}元)，继续持仓；次日留意首次真阳免死1次(收>开且>={prev_c:.2f})与13:45护利"
            elif guard_hit and eff_hm >= 1345:
                s45_msg = f"🚨已触发13:45后摸+8.5%({p85:.2f})回落破+6.5%({p65:.2f})护利止盈(未封板) -> 锁利清仓(封死跌停则DtDefer顺延)！"
            elif is_true_yang:
                s45_msg = f"当前未封板但呈真阳(现{now_p:.2f}>开{open_p:.2f}且>=昨收{prev_c:.2f}) -> 若未用过免死则触发首次真阳免死1天，若转阴破昨收则15:00清(跌停DtDefer顺延)"
            else:
                s45_msg = (
                    f"13:45护利(摸+8.5%={p85:.2f} 破+6.5%={p65:.2f}/+5.0%={p50:.2f}) | 真阳免死(收>开且>={prev_c:.2f}) | "
                    f"Day0未封次日+0.5%({p05:.2f}) | 跌停顺延线={dt_p:.2f}元(DtDefer)"
                )
            hints.append(f"[s_4to5 四进五 V22.0] {s45_msg}")
        elif k == "duli_20cm":
            d1_intra = (now_p / open_p - 1.0) if (open_p > 0.0 and now_p > 0.0) else 0.0
            cut_px = round(open_p * 0.96, 2) if open_p > 0.0 else 0.0
            if is_suspended:
                hints.append("[duli_20cm 独立20cm V25.0] 今日停牌零成交，顺延观察")
            elif hold_day is None:
                hints.append(
                    f"[duli_20cm 独立20cm V25.0] 持仓天数未传(--hold-day N) | 日内{d1_intra*100:+.2f}%(今开*0.96={cut_px:.2f}元) | 仅D1收盘<=-4%触发次日09:25早撤(D2+不触发)；余持至D4收盘(封20cm涨停续骑<=D8)"
                )
            elif int(hold_day) == 1 and raw_open_p > 0.0 and now_p <= open_p * 0.96 + 1e-6:
                hints.append(
                    f"🚨[V25.0 独立20cm D1走弱<=-4%早撤预警] D1现价{now_p:.2f}<=今开*0.96({cut_px:.2f}, 日内{d1_intra*100:+.2f}%) -> 收盘若仍<={cut_px:.2f}，触发D2_OPEN_EARLY_CUT次日09:25开盘早撤！"
                )
            elif int(hold_day) == 1:
                hints.append(
                    f"[duli_20cm 独立20cm V25.0] D1/8持仓 | 日内{d1_intra*100:+.2f}% (D1早撤线今开*0.96={cut_px:.2f}元) | 未触-4%则持至D4收盘(封20cm涨停续骑<=D8)"
                )
            elif int(hold_day) >= 4:
                hd_n = int(hold_day)
                if (is_zt_now or (zt_p > 0.0 and now_p >= zt_p - 0.011)) and hd_n < 8:
                    hints.append(
                        f"🔥[V25.0 独立20cm D{hd_n}封死20cm涨停续骑] 封板中({zt_p:.2f}元) -> 按P5延展持仓至下一交易日(上限D8)"
                    )
                elif is_dt_locked:
                    hints.append(
                        f"🚨[V25.0 独立20cm D{hd_n}跌停顺延] 跌停封死({dt_p:.2f}元) -> 顺延至首个非一字跌停开盘清仓"
                    )
                else:
                    hints.append(
                        f"🔔[V25.0 独立20cm D{hd_n}到期/开板清仓] 当前非涨停({now_p:.2f}元) -> 今日15:00收盘卖出(跌停顺延)"
                    )
            else:
                hints.append(
                    f"[duli_20cm 独立20cm V25.0] 持仓D{int(hold_day)}/4(<=D8，非D1不触发-4%早撤) | 持至D4收盘，D4封死20cm涨停则续骑至首个非涨停收盘"
                )
        elif k == "duli_5b":
            eff_p95 = p95_line if (p95_line is not None and p95_line > 0.0) else (float(quote["p95_line"]) if quote.get("p95_line") else None)
            p95_hit = False
            if eff_p95 is not None and eff_p95 > 0.0:
                trig_95 = round(eff_p95 + 0.01, 2)
                if (not is_suspended) and (high_p >= trig_95 - 1e-6 or now_p >= trig_95 - 1e-6):
                    p95_hit = True
                    hints.append(
                        f"🚨[V25.0 独立五板 95%严重异动止盈触发] 最高{high_p:.2f}/现价{now_p:.2f} >= 95%线+0.01({trig_95:.2f}) -> 立即按95%线止盈清仓！"
                    )
                _p95_pct = (eff_p95 / prev_c - 1.0) * 100.0 if prev_c > 0 else 0.0
                p95_s = f"95%异动止盈涨幅={_p95_pct:+.2f}%(距当前{(eff_p95 / now_p - 1.0) * 100.0:+.2f}%)" if now_p > 0 else f"95%异动止盈涨幅={_p95_pct:+.2f}%"
            else:
                p95_s = "95%严重异动止盈线待日线核对"
            if hold_day is not None and int(hold_day) >= 4:
                hd_5b = int(hold_day)
                if is_dt_locked:
                    hints.append(
                        f"🚨[V25.0 独立五板 D{hd_5b}跌停顺延] 跌停封死({dt_p:.2f}元) -> 顺延次日非一字跌停开盘清仓"
                    )
                else:
                    hints.append(
                        f"🔔[V25.0 独立五板 D4收盘卖出] {p95_s} | 未触95%线则今日15:00收盘清仓(跌停顺延)"
                    )
            elif not p95_hit:
                hd_lbl = f"持仓D{int(hold_day)}/4" if hold_day is not None else "持仓天数未传(--hold-day N)"
                hints.append(
                    f"[duli_5b 独立五板 V25.0] {hd_lbl} | {p95_s} | 次开<=+5.5%买入，D2至D4触95%线即止盈，否则D4收盘清仓"
                )
        elif k == "duli_kayidong":
            eff_p95 = p95_line if (p95_line is not None and p95_line > 0.0) else (float(quote["p95_line"]) if quote.get("p95_line") else None)
            cut5_px = round(prev_c * 0.95, 2) if prev_c > 0.0 else 0.0
            hd_kd_val = int(hold_day) if hold_day is not None else None
            hd_kd_lbl = f"持仓D{hd_kd_val}/2" if hd_kd_val is not None else "持仓天数未传(--hold-day N, 默认按D1看)"
            p95_s = (
                f"95%异动止盈线={eff_p95:.2f}元(距今{(eff_p95 / now_p - 1.0) * 100.0:+.2f}%)"
                if (eff_p95 is not None and eff_p95 > 0.0 and now_p > 0.0)
                else (f"95%异动止盈线={eff_p95:.2f}元" if (eff_p95 is not None and eff_p95 > 0.0) else "95%异动止盈线待日线核对")
            )
            cut5_s = f"D1早盘-5%斩仓线={cut5_px:.2f}元" if cut5_px > 0.0 else "D1早盘-5%斩仓线待昨收核对"
            if sealed_board is True:
                zt_brk_s = "买日封板(buy_day_sealed=True): D1 14:55走ZTBreak_Close(CLOSE_NOT_ZT未封清仓)"
            elif sealed_board is False:
                zt_brk_s = "买日未封(buy_day_sealed=False): D1 14:55=NONE留仓，T+2 14:55 CLOSE_FORCE"
            else:
                zt_brk_s = "买日封板状态未传(--sealed-board yes/no): 若买日封死则D1 14:55走ZTBreak_Close(CLOSE_NOT_ZT)"
            if is_suspended:
                hints.append(f"[s_duli_kayidong 独立卡异动 S6.1] {hd_kd_lbl} | 今日停牌零成交，顺延观察 | {p95_s} | {zt_brk_s}")
            elif hd_kd_val is not None and hd_kd_val >= 3:
                if is_dt_locked:
                    hints.append(f"🚨[S6.1 s_duli_kayidong D{hd_kd_val}超期跌停顺延] 跌停封死({dt_p:.2f}元) -> 顺延至次日非一字跌停开盘必清(SELL_0925_CUT_BELOW=9999.0 + T+2 14:55 CLOSE_FORCE)")
                else:
                    hints.append(f"🚨[S6.1 s_duli_kayidong D{hd_kd_val}超期必清] hold_day={hd_kd_val}>=3 -> 开盘必清(SELL_0925_CUT_BELOW=9999.0) + 14:55 CLOSE_FORCE")
            else:
                p95_hit = False
                if (eff_p95 is not None and eff_p95 > 0.0) and (high_p >= eff_p95 - 1e-6 or now_p >= eff_p95 - 1e-6):
                    p95_hit = True
                    hints.append(
                        f"🚨[S6.1 s_duli_kayidong 95%异动止盈触发] {hd_kd_lbl} | 最高{high_p:.2f}/现价{now_p:.2f} >= 95%止盈线({eff_p95:.2f}) -> 立即按95%线兑现(含涨停板)！"
                    )
                if (hd_kd_val in (None, 1)) and raw_open_p > 0.0 and cut5_px > 0.0 and raw_open_p <= cut5_px + 1e-6 and eff_hm <= 935:
                    hints.append(
                        f"🚨[S6.1 s_duli_kayidong D1早盘-5%斩仓触发] {hd_kd_lbl} | 今开{raw_open_p:.2f} <= {cut5_px:.2f}(-5%) -> 09:25/早盘破位清仓！"
                    )
                if is_dt_locked:
                    hints.append(f"🚨[S6.1 s_duli_kayidong 跌停顺延] {hd_kd_lbl} | 跌停封死({dt_p:.2f}元)暂缓，开板或次日09:25清仓 | T+2 14:55 CLOSE_FORCE")
                elif hd_kd_val == 2 and eff_hm >= 1455:
                    hints.append(
                        f"🔔[S6.1 s_duli_kayidong T+2 14:55 CLOSE_FORCE 强制清仓] {hd_kd_lbl} | {p95_s} | 无论是否涨停，今日14:55强制尾盘清仓！"
                    )
                elif not p95_hit:
                    hints.append(
                        f"[s_duli_kayidong 独立卡异动 S6.1] {hd_kd_lbl} | {p95_s} | {cut5_s} | T+2 14:55 CLOSE_FORCE强制清仓 | {zt_brk_s}"
                    )
        elif k == "s_fangong":
            lim_fg = min(zt_p, round(open_p * 1.005, 2)) if (zt_p > 0.0 and open_p > 0.0) else 0.0
            hd_fg = f"持仓D{int(hold_day)}/5" if hold_day is not None else "持仓天数未传(--hold-day N)"
            if is_dt_locked:
                hints.append(f"🚨[V23.1 反攻 跌停顺延] {hd_fg} | 跌停封死({dt_p:.2f}元)无法卖出，顺延至次日非一字跌停开盘")
            elif hold_day is not None and int(hold_day) >= 5:
                hints.append(f"🔔[V23.1 反攻 D{int(hold_day)}到期尾盘清仓] 最晚第5交易日15:00收盘清仓(跌停/停牌顺延)")
            else:
                hints.append(
                    f"[s_fangong 反攻 V23.1] {hd_fg} | 买价上限min(涨停{zt_p:.2f},开*1.005)={lim_fg:.2f}元 | 不设盘中提前止损；遇前7策略出票09:25清仓让路，否则D5收盘清"
                )
        elif k == "s_abn12":
            eff_p93 = p93_line if (p93_line is not None and p93_line > 0.0) else (float(quote["p93_line"]) if quote.get("p93_line") else None)
            p93_s = f"93%止盈线={eff_p93:.2f}元" if (eff_p93 is not None and eff_p93 > 0.0) else "93%止盈线待日线核对"
            hd_abn = f"持仓D{int(hold_day)}" if hold_day is not None else "持仓天数未传(--hold-day N)"
            if is_suspended:
                hints.append(f"[s_abn12 控异动 S6.0] {hd_abn} | 今日停牌零成交，顺延观察")
            elif (eff_p93 is not None and eff_p93 > 0.0) and (high_p >= eff_p93 - 1e-6 or now_p >= eff_p93 - 1e-6):
                hints.append(
                    f"🚨[S6.0 s_abn12 93%止盈触发] 最高{high_p:.2f}/现价{now_p:.2f} >= 93%止盈线({eff_p93:.2f}) -> 立即按93%线止盈清仓！"
                )
            elif is_dt_locked:
                hints.append(f"🚨[S6.0 s_abn12 跌停顺延] {hd_abn} | 跌停封死({dt_p:.2f}元)无法卖出，顺延至次日非一字跌停开盘")
            else:
                hints.append(
                    f"[s_abn12 控异动 S6.0] {hd_abn} | {p93_s} | S4_Pure T+1(14:55未板清) / C3_A14 T+2 KeepZT + 93%止盈 | plan_A无条件09:25让路前10策略（20cm持仓不让路给s_abn12）"
                )
        elif k == "duli_4b":
            hd_4b = f"持仓D{int(hold_day)}" if hold_day is not None else "持仓T+1+"
            if is_suspended:
                hints.append(f"[s_duli_4b 独立四板 S6.0] {hd_4b} | 今日停牌零成交，顺延观察")
            elif is_dt_locked:
                hints.append(f"🚨[S6.0 s_duli_4b 跌停顺延] {hd_4b} | 跌停封死({dt_p:.2f}元)无法卖出，顺延至次日非一字跌停开盘")
            elif is_zt_now:
                hints.append(f"[s_duli_4b 独立四板 S6.0] {hd_4b} | 当前封涨停({zt_p:.2f}元)，继续持仓骑乘（13:45后若开板立即触发自动清仓）")
            elif eff_hm >= 1345:
                hints.append(
                    f"🚨[S6.0 s_duli_4b CLOSE_1345_NOT_ZT 触发] {hd_4b} | 当前{eff_hm:04d}>=1345 且未封涨停(现价{now_p:.2f}<涨停{zt_p:.2f}) -> QMT自动全清卖出，请核对成交！"
                )
            else:
                hints.append(
                    f"[s_duli_4b 独立四板 S6.0] {hd_4b} | 当前{eff_hm:04d}<1345 正常持仓观察（不设早盘破均线或回撤止盈，等待13:45判定未封清仓/封板续骑）"
                )
        elif k == "manual_astock2_park":
            cur_pct_p = float(quote.get("pct", 0.0))
            if is_suspended:
                hints.append("[manual_astock2_park 停泊仓] 今日停牌，继续持有，暂停自动让路/尾盘换仓")
            elif is_dt_locked:
                hints.append("[manual_astock2_park 停泊仓] 当前封死跌停，14:54尾盘独立四板联动换仓将自动阻断")
            elif is_zt_now:
                hints.append(
                    f"[manual_astock2_park 停泊仓] 当前封涨停({cur_pct_p:+.2f}%)，若收盘封板则次日触发PrevZT锁仓保护(09:25/14:54均不让路)"
                )
            else:
                hints.append(
                    f"[manual_astock2_park 停泊仓] 当前涨跌幅{cur_pct_p:+.2f}% | 默认全天不动；遇高顺位让路(屏蔽周一s_1to2直买/s_fangong/s_duli_20cm，s_1to2突破仅触价0.0%急卖)；14:54若T+1可卖且非昨涨停可联动换入独立四板"
                )
        else:
            hints.append(f"[{k} {rule['name']}] 买窗: {rule['buy_window']} | 离场: {rule['exit_rule']}")
    return hints


def bare_code(raw: str) -> str:
    s = raw.strip().upper()
    for p in ("SH", "SZ", "BJ", ".SS", ".SZ", ".SH", ".BJ"):
        if s.startswith(p) and len(s) > len(p):
            s = s[len(p):]
        if s.endswith(p):
            s = s[:-len(p)]
    return s.zfill(6)


def market_prefix(code: str) -> str:
    if code.startswith(("6", "5")):
        return "sh"
    if code.startswith(("0", "3", "1")):
        return "sz"
    return "bj"


def benchmark_index(code: str) -> tuple[str, str]:
    if code.startswith(("688", "689")):
        return "sh000688", "科创50(000688)"
    if code.startswith("6"):
        return "sh000002", "上证A指(000002)"
    if code.startswith(("300", "301")):
        return "sz399102", "创业板综(399102)"
    return "sz399107", "深证A指(399107)"


def _parse_qq_vwap(f: list[str], prev_c: float, now_p: float, code: str) -> float:
    vwap = 0.0
    try:
        parts = str(f[35] or "").split("/") if len(f) > 35 else []
        if len(parts) >= 3:
            vol_lots = float(parts[1] or 0.0)
            amt_yuan = float(parts[2] or 0.0)
            if vol_lots > 0.0 and amt_yuan > 0.0:
                vwap = amt_yuan / (vol_lots * 100.0)
        if vwap <= 0.0 and len(f) > 37:
            vol_lots = float(f[36] or 0.0)
            amt_wan = float(f[37] or 0.0)
            if vol_lots > 0.0 and amt_wan > 0.0:
                vwap = (amt_wan * 10000.0) / (vol_lots * 100.0)
    except Exception:
        vwap = 0.0
    if vwap <= 0.0 or now_p <= 0.0 or (not (0.65 * now_p <= vwap <= 1.35 * now_p)):
        return 0.0
    if prev_c > 0.0:
        lim = 0.30 if str(code).startswith(("43", "83", "87", "92")) else (0.20 if str(code).startswith(("30", "68")) else 0.10)
        if not (prev_c * (1.0 - lim) * 0.99 <= vwap <= prev_c * (1.0 + lim) * 1.01):
            return 0.0
    return round(vwap, 4)


def fetch_sina_5m_kline(symbol: str, datalen: int = 50) -> list[dict]:
    url = (
        f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/"
        f"CN_MarketDataService.getKLineData?symbol={symbol}&scale=5&ma=no&datalen={datalen}"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    txt = _NO_PROXY_OPENER.open(req, timeout=2.5).read().decode("utf-8", "ignore")
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j <= i:
        return []
    rows = json.loads(txt[i : j + 1])
    return [
        {
            "day": r["day"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "volume": float(r.get("volume") or 0.0),
            "amount": float(r.get("amount") or 0.0),
        }
        for r in rows
    ]


def fetch_tencent_quotes(symbols: list[str]) -> dict[str, dict]:
    url = "http://qt.gtimg.cn/q=" + ",".join(symbols)
    req = urllib.request.Request(url, headers=HEADERS)
    raw = _NO_PROXY_OPENER.open(req, timeout=2.5).read().decode("gbk", "ignore")
    out = {}
    for ln in raw.strip().splitlines():
        if "=" not in ln or "~" not in ln:
            continue
        lhs, rhs = ln.split("=", 1)
        sym = lhs.split("_")[-1].strip()
        f = rhs.strip('";').split("~")
        if len(f) < 49:
            continue
        prev_c = float(f[4] or 0)
        now_p = float(f[3] or 0) or prev_c
        open_p = float(f[5] or 0)
        open_pct = ((open_p / prev_c - 1.0) * 100.0) if (open_p > 0 and prev_c > 0) else 0.0
        out[sym] = {
            "symbol": sym,
            "code": f[2],
            "name": f[1],
            "now": now_p,
            "prev_close": prev_c,
            "open": open_p,
            "open_pct": round(open_pct, 2),
            "pct": float(f[32] or 0),
            "high": float(f[33] or 0),
            "low": float(f[34] or 0),
            "bid1": float(f[9] or 0),
            "bid1_vol": int(float(f[10] or 0)),
            "ask1": float(f[19] or 0),
            "ask1_vol": int(float(f[20] or 0)),
            "volume": float(f[6] or 0),
            "turn_pct": float(f[38] or 0),
            "float_mcap_yi": float(f[44] or 0),
            "total_mcap_yi": float(f[45] or 0),
            "zt_price": float(f[47] or 0),
            "dt_price": float(f[48] or 0),
            "vwap": _parse_qq_vwap(f, prev_c, now_p, f[2]),
            "raw_time": f[30],
        }
    return out


def fetch_sina_kline(symbol: str, datalen: int = 36) -> list[dict]:
    url = (
        f"https://quotes.sina.cn/cn/api/jsonp_v2.php/var/"
        f"CN_MarketDataService.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={datalen}"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    txt = _NO_PROXY_OPENER.open(req, timeout=2.5).read().decode("utf-8", "ignore")
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j <= i:
        return []
    rows = json.loads(txt[i : j + 1])
    return [
        {
            "day": r["day"],
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
        }
        for r in rows
    ]


def fetch_abnormal_notices(code: str) -> list[dict]:
    url = (
        f"https://np-anotice-stock.eastmoney.com/api/security/ann?"
        f"sr=-1&page_size=20&page_index=1&ann_type=A&stock_list={code}"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    data = json.loads(_NO_PROXY_OPENER.open(req, timeout=2.5).read().decode("utf-8", "ignore"))
    items = data.get("data", {}).get("list", []) or []
    hits = []
    for it in items:
        title = it.get("title", "")
        ndate = (it.get("notice_date") or "")[:10]
        if "股票交易异常波动公告" in title or ("异常波动公告" in title and "严重" not in title):
            hits.append({"notice_date": ndate, "title": title})
    return hits


def calc_window_threshold(
    past_closes: list[tuple[str, float]],
    idx_map: dict[str, float],
    idx_ref: float,
    max_days: int,
    target_dev: float,
    ref_prev_close: float,
    reset_floor_day: str | None = None,
) -> dict:
    """计算连续 1..max_days 个交易日内（含目标日当天）触发 target_dev (1.00 或 2.00) 的最紧价格。
    past_closes 为目标日之前的历史收盘序列（按日期升序，past_closes[-1] 为目标日前一交易日收盘）。
    若窗口长度 k 天（含目标日），则基准日为 past_closes[-k]；若历史已触发严重异动则不跨越 reset_floor_day 之前！
    """
    best = None
    limit_k = min(max_days, len(past_closes))
    for k in range(1, limit_k + 1):
        b_day, b_close = past_closes[-k]
        if reset_floor_day and b_day < reset_floor_day:
            break
        b_idx = idx_map.get(b_day)
        if not b_idx or b_close <= 0:
            continue
        idx_chg = idx_ref / b_idx - 1.0
        p_hard = b_close * (1.0 + target_dev + idx_chg)
        if best is None or p_hard < best["p_hard"]:
            p_98 = b_close * (1.0 + (target_dev - 0.02) + idx_chg)
            p_95 = b_close * (1.0 + (target_dev - 0.05) + idx_chg)
            p_93 = b_close * (1.0 + (target_dev - 0.07) + idx_chg)
            best = {
                "window_days": k,
                "base_day": b_day,
                "base_close": round(b_close, 2),
                "idx_chg_pct": round(idx_chg * 100.0, 2),
                "p_93": round(p_93, 2),
                "p_95": round(p_95, 2),
                "p_98": round(p_98, 2),
                "p_hard": round(p_hard, 2),
                "hard_vs_prev_pct": round((p_hard / ref_prev_close - 1.0) * 100.0, 2) if ref_prev_close > 0 else 0.0,
            }
    return best or {}


def analyze_one(
    code: str,
    quotes: dict,
    klines: dict,
    notices: list[dict],
    notice_err: str | None,
    strategy: str = "",
    xq_cnt: int | None = None,
    d2_seal_ratio: float | None = None,
    sealed_board: bool | None = None,
    bars_5m: list[dict] | None = None,
    risk7_cnt: int | None = None,
    hold_day: int | None = None,
    reopen_cnt: int | None = None,
    vwap_streak: int | None = None,
    now_hm: int | None = None,
    buy_date: str | None = None,
) -> dict:
    sym = market_prefix(code) + code
    idx_sym, idx_label = benchmark_index(code)
    q = quotes.get(sym, {})
    k_stk = klines.get(sym, [])
    k_idx = klines.get(idx_sym, [])
    q_idx = quotes.get(idx_sym, {})

    if not q or not k_stk or not k_idx:
        return {"code": code, "error": "行情或日线数据缺失"}

    live_day = q["raw_time"][:8]
    live_day_fmt = f"{live_day[:4]}-{live_day[4:6]}-{live_day[6:8]}" if len(live_day) >= 8 else ""

    if k_stk and k_stk[-1]["day"] == live_day_fmt:
        past_stk = [(r["day"], r["close"]) for r in k_stk[:-1]]
    else:
        past_stk = [(r["day"], r["close"]) for r in k_stk]

    idx_map = {r["day"]: r["close"] for r in k_idx}
    idx_now = q_idx.get("now") or (k_idx[-1]["close"] if k_idx else 1.0)

    prev_c = q["prev_close"]
    now_p = q["now"]

    rst10_day = rst30_day = None
    try:
        if past_stk and code[:2] in ("60", "00", "30", "68"):
            import s44_rules_engine as _s44_eng
            _cal_sfc = _s44_eng.get_sfc_calendar()
            _sig_chk = past_stk[-1][0]
            if _cal_sfc and _sig_chk > _cal_sfc[-1]:
                _sig_chk = _cal_sfc[-1]
            _abn = _s44_eng.compute_abn_spaces_with_reset(code, _sig_chk)
            rst10_day = _abn.get("last_reset_10d")
            rst30_day = _abn.get("last_reset_30d")
    except Exception as exc:
        print(f"[WARN astock_intraday_check] compute_abn_spaces_with_reset({code}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)

    today_10d = calc_window_threshold(past_stk, idx_map, idx_now, 10, 1.00, prev_c, reset_floor_day=rst10_day)
    today_30d = calc_window_threshold(past_stk, idx_map, idx_now, 30, 2.00, prev_c, reset_floor_day=rst30_day)

    past_for_tmr = past_stk + [(live_day_fmt or "TODAY", now_p)]
    idx_map_tmr = dict(idx_map)
    idx_map_tmr[live_day_fmt or "TODAY"] = idx_now
    tmr_10d = calc_window_threshold(past_for_tmr, idx_map_tmr, idx_now, 10, 1.00, now_p, reset_floor_day=rst10_day)

    is_20cm = code.startswith(("300", "301", "688", "689"))
    lim_mult = 1.20 if is_20cm else 1.10
    safe_close_today = round(tmr_10d["p_hard"] / lim_mult - 0.01, 2) if tmr_10d else None

    recent_10_days_cutoff = past_stk[-10][0] if len(past_stk) >= 10 else (past_stk[0][0] if past_stk else "")
    recent_notices = [n for n in notices if n["notice_date"] >= recent_10_days_cutoff]

    res = {
        "code": code,
        "name": q["name"],
        "benchmark": idx_label,
        "quote": q,
        "today_10d_100": today_10d,
        "today_30d_200": today_30d,
        "tomorrow_10d_100_if_close_now": tmr_10d,
        "today_close_below_for_tmr_zt_safe": safe_close_today,
        "recent_10d_abnormal_notices": recent_notices,
        "recent_10d_notice_count": len(recent_notices),
        "notice_error": notice_err,
    }
    if strategy:
        _strat_norm_ic = strategy.strip().lower()
        if _strat_norm_ic in ("duli_kayidong", "s_duli_kayidong", "kayidong", "独立卡异动"):
            _p95_cands = [x["p_95"] for x in (today_10d, today_30d) if isinstance(x, dict) and x.get("p_95")]
            _p95_arg = min(_p95_cands) if _p95_cands else None
        else:
            _p95_arg = today_10d.get("p_95") if today_10d else None
        res["strategy_advice"] = build_strategy_intraday_hint(
            strategy,
            q,
            xq_cnt=xq_cnt,
            d2_seal_ratio=d2_seal_ratio,
            sealed_board=sealed_board,
            risk7_cnt=risk7_cnt,
            hold_day=hold_day,
            reopen_cnt=reopen_cnt,
            vwap_streak=vwap_streak,
            now_hm=now_hm,
            bars_5m=bars_5m,
            p95_line=_p95_arg,
            buy_date=buy_date,
            p93_line=(today_10d.get("p_93") if today_10d else None),
        )
    return res


def fmt_pct(val: float) -> str:
    if val > 0:
        return f"正{val:.2f}%"
    if val < 0:
        return f"负{abs(val):.2f}%"
    return "0.00%"


def _scrub_bare_prices_pct_only(text: str) -> str:
    """Strip bare yuan prices from strategy advice for --broadcast-pct-only without corrupting times/pct/pp/wan."""
    s = str(text or "")
    # 1) Remove parenthesized price details like (10.52), (18.00元), (穿价10.99), (VWAP10.60), (现10.52<10.60)
    s = re.sub(
        r"[（(]\s*(?:穿价|限价|现价?|开盘?|今开|昨收|最高|最低|涨停价?|跌停价?|均价|VWAP|93%线|95%线|触发价|止盈价|目标价?)?\s*[=:]?\s*\d+\.\d{1,2}元?(?:\s*(?:<=|>=|<|>|/|至)\s*(?:穿价|限价|现价?|开盘?|均价|VWAP|涨停价?|跌停价?)?\s*\d+\.\d{1,2}元?)*\s*[)）]",
        "",
        s,
    )
    # 2) Strip labeled decimal prices (requires decimal point so HH:MM, 2000万, 4根, 5m are NEVER matched; excludes %, pp, 万, 亿, 倍)
    s = re.sub(
        r"(现价?|今?开|昨收|涨停价?|跌停价?|最高|最低|VWAP|均价|93%线|95%线|触发价|止盈价|目标价?|穿价|挂单价?|限价?)\s*[=:]?\s*\d+\.\d{1,2}(?![%％pP万亿倍:])元?",
        r"\1",
        s,
    )
    # 3) Strip comparator/equals bare decimal prices (e.g. =11.20, <=10.65, <10.60, >10.10) excluding %, pp, 万, 亿, 倍, HH:MM
    s = re.sub(
        r"(<=|>=|<|>|=)\s*\d+\.\d{1,2}(?![%％pP万亿倍:])元?",
        r"\1对应线",
        s,
    )
    # 4) Strip standalone yuan literals like 12.34元 or 12元
    s = re.sub(r"\d+(?:\.\d+)?元", "对应价位", s)
    # 5) Clean any leftover empty parens or double spaces
    s = re.sub(r"[（(]\s*[)）]", "", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def _strip_bare_prices_from_result_json(r: dict) -> dict:
    """Produce a zero-bare-price copy of analyze_one result for --json --broadcast-pct-only."""
    if not isinstance(r, dict) or "error" in r:
        return r
    out = dict(r)
    q = dict(r.get("quote") or {})
    prev_c_b = float(q.get("prev_close") or 0.0)
    if prev_c_b > 0.0:
        q["high_pct"] = round((float(q.get("high") or 0.0) / prev_c_b - 1.0) * 100.0, 2)
        q["low_pct"] = round((float(q.get("low") or 0.0) / prev_c_b - 1.0) * 100.0, 2)
    for k in ("now", "open", "prev_close", "high", "low", "zt_price", "dt_price", "bid1", "ask1"):
        q.pop(k, None)
    out["quote"] = q
    for wk in ("today_10d_100", "today_30d_200", "tomorrow_10d_100_if_close_now"):
        if isinstance(out.get(wk), dict):
            w = dict(out[wk])
            for pk in ("base_close", "p_93", "p_95", "p_98", "p_hard"):
                w.pop(pk, None)
            out[wk] = w
    sc_b = out.pop("today_close_below_for_tmr_zt_safe", None)
    if sc_b is not None and prev_c_b > 0.0:
        out["today_close_below_for_tmr_zt_safe_pct"] = round((float(sc_b) / prev_c_b - 1.0) * 100.0, 2)
    if isinstance(out.get("strategy_advice"), list):
        out["strategy_advice"] = [_scrub_bare_prices_pct_only(a) for a in out["strategy_advice"]]
    return out


def _get_d4b_tail_traffic_light_safe() -> dict:
    try:
        import duli_4b_tail_scanner as _d4b_tl_mod
        return _d4b_tl_mod.compute_d4b_tail_traffic_light()
    except Exception as exc:
        print(f"[WARN astock_intraday_check] d4b traffic light failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return {"light": "GREEN_EMPTY", "label": "绿灯无候选(查询异常)", "detail": f"err:{type(exc).__name__}"}


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="A股盘中1秒异动与竞价只读核查 (V25.0)")
    ap.add_argument("tickers", nargs="+", help="股票代码，如 600838 000678")
    ap.add_argument("--json", action="store_true", help="输出JSON")
    ap.add_argument("--broadcast-pct-only", action="store_true", help="纯百分比播报模式(隐藏所有裸价，仅输出涨跌幅%%/换手%%/异动空间%%/策略建议与尾盘四板红绿灯)")
    ap.add_argument("--strategy", type=str, default="", help="附加策略盘中盯盘与撤单提醒: s_high/s_3to4/s_1to2/s_2to3/s_20cm/s_20cm_l4_v11/s_20cm_l2_inst/s_20cm_l1_lowopen/s_abn12/s_4to5/s_fangong/duli_20cm/duli_5b/duli_kayidong/duli_4b/manual_astock2_park/all (s_pry已[RETIRED])")
    ap.add_argument("--xq-cnt", type=int, default=None, help="可选：s_1to2 D1~D3 09:25前雪球帖数，用于判定暗牌豁免")
    ap.add_argument("--d2-seal-ratio", type=float, default=None, help="可选：s_1to2 D2封成比 (如0.18)，用于判定暗牌豁免")
    ap.add_argument("--sealed-board", type=str, default="", choices=["", "yes", "no"], help="可选：s_2to3/duli_kayidong 买入日是否封死涨停 (yes/no)")
    ap.add_argument("--risk7-cnt", type=int, default=None, help="可选：s_3to4 V23.2 7项风险因子命中数")
    ap.add_argument("--hold-day", type=int, default=None, help="可选：持仓天数 (买入次日=1，用于 s_2to3 / duli_20cm / duli_5b / duli_kayidong / s_fangong)")
    ap.add_argument("--reopen-cnt", type=int, default=None, help="可选：覆盖5m二次炸板次数")
    ap.add_argument("--vwap-streak", type=int, default=None, help="可选：覆盖5m连续破VWAP根数")
    ap.add_argument("--now-hm", type=int, default=None, help="可选：覆盖当前HHMM时间(如1320)")
    ap.add_argument("--buy-date", type=str, default="", help="可选：买入日期YYYY-MM-DD（用于 S5.0 s_1to2 S1c 09:35弱退核验）")
    args = ap.parse_args()

    sealed_flag = True if args.sealed_board == "yes" else (False if args.sealed_board == "no" else None)

    codes = [bare_code(t) for t in args.tickers]
    stk_syms = [market_prefix(c) + c for c in codes]
    idx_syms = sorted({benchmark_index(c)[0] for c in codes})
    all_syms = stk_syms + idx_syms

    klines = {}
    klines_5m = {}
    notices = {}
    notice_errs = {}
    need_5m = bool(args.strategy.strip())

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(all_syms) + len(codes) * 2 + 2)) as ex:
        fut_quotes = ex.submit(fetch_tencent_quotes, all_syms)
        fut_klines = {sym: ex.submit(fetch_sina_kline, sym, 36) for sym in all_syms}
        fut_5m = {sym: ex.submit(fetch_sina_5m_kline, sym, 50) for sym in stk_syms} if need_5m else {}
        fut_notices = {c: ex.submit(fetch_abnormal_notices, c) for c in codes}

        try:
            quotes = fut_quotes.result(timeout=4.0)
        except Exception as exc:
            print(f"[ERROR astock_intraday_check] fetch_tencent_quotes failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            quotes = {}
        for sym, fut in fut_klines.items():
            try:
                klines[sym] = fut.result()
            except Exception as exc:
                print(f"[WARN astock_intraday_check] fetch_sina_kline({sym}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                klines[sym] = []
        for sym, fut in fut_5m.items():
            try:
                klines_5m[sym] = fut.result()
            except Exception as exc:
                print(f"[ERROR astock_intraday_check] fetch_sina_5m_kline({sym}) failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                klines_5m[sym] = []
        for c, fut in fut_notices.items():
            try:
                notices[c] = fut.result()
                notice_errs[c] = None
            except Exception as e:
                notices[c] = []
                notice_errs[c] = str(e)

    results = [
        analyze_one(
            c, quotes, klines, notices[c], notice_errs[c],
            strategy=args.strategy, xq_cnt=args.xq_cnt,
            d2_seal_ratio=args.d2_seal_ratio, sealed_board=sealed_flag,
            bars_5m=klines_5m.get(market_prefix(c) + c, []),
            risk7_cnt=args.risk7_cnt,
            hold_day=args.hold_day,
            reopen_cnt=args.reopen_cnt,
            vwap_streak=args.vwap_streak,
            now_hm=args.now_hm,
            buy_date=args.buy_date or None,
        )
        for c in codes
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if args.json:
        out_res = [_strip_bare_prices_from_result_json(r) for r in results] if args.broadcast_pct_only else results
        out_j = {"system_version": SYSTEM_VERSION, "elapsed_ms": round(elapsed_ms, 1), "results": out_res}
        if args.broadcast_pct_only:
            out_j["d4b_tail_traffic_light"] = _get_d4b_tail_traffic_light_safe()
        print(json.dumps(out_j, ensure_ascii=False, indent=2))
        return

    if args.broadcast_pct_only:
        d4b_tl = _get_d4b_tail_traffic_light_safe()
        for r in results:
            if "error" in r:
                print(f"[{r['code']}] 错误：{r['error']}")
                continue
            q = r["quote"]
            t10 = r["today_10d_100"]
            t30 = r["today_30d_200"]
            tm10 = r["tomorrow_10d_100_if_close_now"]
            prev_c_b = float(q.get("prev_close") or 0.0)
            hi_pct_b = ((float(q.get("high") or 0.0) / prev_c_b - 1.0) * 100.0) if prev_c_b > 0.0 else 0.0
            lo_pct_b = ((float(q.get("low") or 0.0) / prev_c_b - 1.0) * 100.0) if prev_c_b > 0.0 else 0.0
            print(
                f"【{r['code']} {r['name']}】现涨 {fmt_pct(q['pct'])} | 今开 {fmt_pct(q['open_pct'])} | "
                f"最高 {fmt_pct(hi_pct_b)} 最低 {fmt_pct(lo_pct_b)} | "
                f"换手 {q['turn_pct']:.2f}% 流值 {q['float_mcap_yi']:.1f}亿"
            )
            if t10:
                today_hit = "【今日涨停即触线】" if q["zt_price"] >= t10["p_hard"] else "【今日涨停安全】"
                print(
                    f"  · 今日10日100%异动（对标{r['benchmark']}，基准 {t10['base_day']}）："
                    f"100%硬线距昨收空间 {fmt_pct(t10['hard_vs_prev_pct'])} {today_hit}"
                )
            if t30:
                t30_hit = "【今日涨停触30日线】" if q["zt_price"] >= t30["p_hard"] else "【今日涨停未触30日线】"
                print(
                    f"  · 今日30日200%异动（基准 {t30['base_day']}）："
                    f"200%硬线距昨收空间 {fmt_pct(t30['hard_vs_prev_pct'])} {t30_hit}"
                )
            if tm10:
                sc_b = r.get("today_close_below_for_tmr_zt_safe")
                sc_pct_s = f"{fmt_pct((float(sc_b) / prev_c_b - 1.0) * 100.0)}" if (sc_b and prev_c_b > 0.0) else "未知%"
                print(
                    f"  · 明日10日100%预演（基准 {tm10['base_day']}）："
                    f"明日硬线距现价空间 {fmt_pct(tm10['hard_vs_prev_pct'])}（今日收盘涨幅不超 {sc_pct_s} 则明日涨停安全）"
                )
            if r["notice_error"]:
                print(f"  · 近10日同向普通异动公告：公告接口超时（{r['notice_error']}）")
            else:
                titles = "；".join(f"{n['notice_date']}" for n in r["recent_10d_abnormal_notices"]) or "无"
                print(f"  · 近10日普通异动公告次数：{r['recent_10d_notice_count']}次（日期：{titles}）")
            for adv in r.get("strategy_advice", []):
                print(f"  · 策略盯盘提醒：{_scrub_bare_prices_pct_only(adv)}")
        print(f"[尾盘四板红绿灯] {d4b_tl.get('light', 'GREEN_EMPTY')} | {d4b_tl.get('label', '')} | {d4b_tl.get('detail', '')}")
        print(f"[耗时 {elapsed_ms:.0f} 毫秒 · 纯百分比只读 | {SYSTEM_VERSION}]")
        return

    for r in results:
        if "error" in r:
            print(f"[{r['code']}] 错误：{r['error']}")
            continue
        q = r["quote"]
        t10 = r["today_10d_100"]
        t30 = r["today_30d_200"]
        tm10 = r["tomorrow_10d_100_if_close_now"]
        print(
            f"【{r['code']} {r['name']}】现价 {q['now']:.2f}元（{fmt_pct(q['pct'])}）| "
            f"今开 {q['open']:.2f}元（{fmt_pct(q['open_pct'])}）| 昨收 {q['prev_close']:.2f}元 | "
            f"涨停 {q['zt_price']:.2f}元 跌停 {q['dt_price']:.2f}元 | "
            f"买一 {q['bid1']:.2f}({q['bid1_vol']}手) 卖一 {q['ask1']:.2f}({q['ask1_vol']}手) | "
            f"换手 {q['turn_pct']:.2f}% 流值 {q['float_mcap_yi']:.1f}亿"
        )
        if t10:
            today_hit = "【今日涨停即触线】" if q["zt_price"] >= t10["p_hard"] else "【今日涨停安全】"
            print(
                f"  · 今日10日100%异动（对标{r['benchmark']}，基准 {t10['base_day']} 收 {t10['base_close']:.2f}元）："
                f"93%提前线 {t10['p_93']:.2f}元 | 98%线 {t10['p_98']:.2f}元 | "
                f"100%硬线 {t10['p_hard']:.2f}元（较昨收{fmt_pct(t10['hard_vs_prev_pct'])}）{today_hit}"
            )
        if t30:
            t30_hit = "【今日涨停触30日线】" if q["zt_price"] >= t30["p_hard"] else "【今日涨停未触30日线】"
            print(
                f"  · 今日30日200%异动（基准 {t30['base_day']} 收 {t30['base_close']:.2f}元）："
                f"200%硬线 {t30['p_hard']:.2f}元（较昨收{fmt_pct(t30['hard_vs_prev_pct'])}）{t30_hit}"
            )
        if tm10:
            print(
                f"  · 明日10日100%预演（基准 {tm10['base_day']} 收 {tm10['base_close']:.2f}元）："
                f"93%提前线 {tm10['p_93']:.2f}元 | 98%线 {tm10['p_98']:.2f}元 | "
                f"100%硬线 {tm10['p_hard']:.2f}元（今日收盘不超 {r['today_close_below_for_tmr_zt_safe']:.2f}元 则明日涨停也不触100%硬线）"
            )
        if r["notice_error"]:
            print(f"  · 近10日同向普通异动公告：公告接口超时（{r['notice_error']}）")
        else:
            titles = "；".join(f"{n['notice_date']}" for n in r["recent_10d_abnormal_notices"]) or "无"
            print(
                f"  · 近10日普通异动公告次数：{r['recent_10d_notice_count']}次（日期：{titles}；满4次触发同向严重异动）"
            )
        for adv in r.get("strategy_advice", []):
            if "🚨" in adv or "V23.2 20cm错杀 午后高点回撤破均价锁盈" in adv:
                print(f"\033[1;31m  · 策略盯盘提醒：{adv}\033[0m")
            else:
                print(f"  · 策略盯盘提醒：{adv}")
    print(f"[耗时 {elapsed_ms:.0f} 毫秒 · 纯只读 | {SYSTEM_VERSION}]")


if __name__ == "__main__":
    main()
