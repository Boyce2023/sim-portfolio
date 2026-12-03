#!/opt/homebrew/bin/python3.13
"""A股盘中1秒异动与竞价核查只读工具 (astock_intraday_check.py)

功能（纯标准库，零第三方依赖，纯只读不写盘，耗时约 0.4~0.9 秒）：
  1. 实时拉取腾讯行情（现价、今开涨幅、现涨幅、最高最低、买一卖一封单量、涨跌停硬字段 f[47]/f[48]、换手率、流通市值）
  2. 按沪深交易所精确对标指数硬算「今日」与「明日预演」的 10日100% / 30日200% 严重异动红线、98%线、93%异动提前线：
       - 沪市主板 (60xxxx)   -> 上证A股指数 (sh000002)
       - 科创板   (688/689)  -> 科创50指数   (sh000688)
       - 深市主板 (00xxxx)   -> 深证A股指数 (sz399107)
       - 创业板   (300/301)  -> 创业板综指   (sz399102)
  3. 拉取东财公告接口核查近 10 个交易日内已披露的「股票交易异常波动公告」次数，预警「10日4次同向严重异动」风险
  4. 可选 --strategy 参数输出对应现役 V23.2 八大策略的盘中买点撤单窗与出场盯盘铁律（含 3to4/20cm错杀/2to3 实时 VWAP/5m 告警）：
       - s_3to4 (三进四 V23.2): 09:30至10:30 突破条件单；>=10:00二次炸板破VWAP卖；13:45护利收紧+6.5%/+8.0%；risk7>=1剥离首真阳免死
       - s_1to2 (一进二 V20): 封二板次日暗牌区 ([-6.5%, +2.5%] 且 雪球<4帖 且 封成比<25%或缺失) 豁免 10:30 破分时均价线弱斩
       - s_2to3 (二进三 V23.2): D3未封>=10:30连破4根5m均价先撤；全体>=13:30连破3根5m均价且<=-2%早撤；封板>+9.2% 09:25止盈或13:45+6.5%护利
       - s_pry  (超跌撬板 V2.1): 09:25<5家熔断 + T+1放飞兼14:55跌1.5%清 + 强阳/止血+3% + T+2~T+4阶梯
       - s_20cm (20cm错杀 V23.2): 保留限价止盈与14:55清仓；>=13:15峰值>=+8.0%回撤>=3.5pp且破VWAP触发红色锁盈告警
       - s_4to5 (四进五 V22.0 RD048+E4_DtDefer): 跌停封死顺延 DtDefer + 13:45护利 + 首次真阳免死1次

用法：
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 600838 000678
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 002205 --strategy s_3to4
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/astock_intraday_check.py 002748 --strategy s_2to3 --json
"""
import argparse
import concurrent.futures
import datetime
import json
from pathlib import Path
import ssl
import sys
import time
import urllib.request

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

SSL_CTX = ssl._create_unverified_context()
HEADERS = {"User-Agent": "Mozilla/5.0"}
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
    except Exception:
        pass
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
        "name": "一进二 V19",
        "buy_window": "周一断层强开 09:25 直买；其余 11:30 前触及点火价买入，11:30 未点火下午撤单",
        "exit_rule": "买日未封板次日<+0.5%于09:25全清；封二板次日(D3)若开盘[-6.5%,+2.5%]且雪球<4帖且D2封成比<25%(或缺失)豁免10:30破均线弱斩，否则10:30未封破均线10:35全卖、14:30后炸板抢跑",
    },
    "s_2to3": {
        "name": "二进三 V23.2",
        "buy_window": "09:25 集合竞价窗口 [-6.5%, +2.5%] 非一字直买",
        "exit_rule": "买日未封死涨停次日>=10:30连破4根5m均价(VWAP)先撤，余至14:55清；全体持仓>=13:30连破3根5m均价且涨幅<=-2.0%早撤；封板极高开>+9.2%非一字09:25止盈，否则13:45摸+8.5%破+6.5%护利+首真阳免死1次",
    },
    "s_pry": {
        "name": "超跌撬板 V2.1",
        "buy_window": "09:25 集合竞价直买（0.0%~+5.0%）",
        "exit_rule": "每日09:25全场竞价涨停<5家熔断清仓；T+1放飞涨停(未板且非D0强真阳CLV>=0.70豁免则14:55跌>1.5%清，D0跌停T+1 09:25止损)；强真阳/昨跌停<10家各+3%(封顶18%)；T+2挂dyn_tp+加成，T+3降+5%+加成，T+4降+2%+加成收盘必清",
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
        if (not is_zt_b) and last_vwap > 0.0 and cl > 0.0 and cl < last_vwap:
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
) -> list[str]:
    """根据策略ID与实时报价生成盘中盯盘与撤单提醒（含 V23.2 三策略隔离卖点告警）。"""
    sid_raw = strategy_id.strip().lower()
    alias_map = {
        "s_20cm_deepopen": "s_20cm",
        "20cm": "s_20cm",
        "20cm错杀": "s_20cm",
        "4to5": "s_4to5",
        "3to4": "s_3to4",
        "2to3": "s_2to3",
        "1to2": "s_1to2",
        "high": "s_high",
        "pry": "s_pry",
    }
    sid = alias_map.get(sid_raw, sid_raw)
    targets = list(STRATEGY_INTRADAY_RULES.keys()) if sid == "all" else ([sid] if sid in STRATEGY_INTRADAY_RULES else [])
    if not targets:
        return []

    op_pct = float(quote.get("open_pct", 0.0)) / 100.0
    prev_c = float(quote.get("prev_close", 0.0))
    now_p = float(quote.get("now", 0.0))
    open_p = float(quote.get("open", 0.0)) or now_p
    zt_p = float(quote.get("zt_price", 0.0)) or (round(prev_c * 1.10, 2) if prev_c > 0 else 999.0)
    dt_p = float(quote.get("dt_price", 0.0)) or (round(prev_c * 0.90, 2) if prev_c > 0 else 0.0)
    is_yz = bool(open_p >= zt_p - 0.005 and quote.get("bid1_vol", 0) > 0 and quote.get("ask1_vol", 0) == 0)
    is_zt_now = bool(zt_p > 0.0 and now_p >= zt_p - 0.005 and int(quote.get("ask1_vol") or 0) == 0)
    is_dt_locked = bool(dt_p > 0.0 and now_p <= dt_p + 0.005 and int(quote.get("bid1_vol") or 0) == 0 and int(quote.get("ask1_vol") or 0) > 0)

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
            if (not is_zt_now) and (not is_dt_locked) and eff_reopen >= 2 and vwap_p > 0.0 and now_p < vwap_p:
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
            hints.append(
                f"[s_3to4 三进四 V23.2] 触发价 {trig_px:.2f}元 | 撤单窗 09:30至10:30 | reopen={eff_reopen} VWAP={vw_s} ({r7_s}) | "
                f"13:45护利: 摸+8.5%({p85:.2f})破+6.5%({p65:.2f},risk7=0)或+8.0%({p80:.2f},risk7>=1并剥离14:55/15:00首真阳免死豁免)"
            )
        elif k == "s_1to2":
            eff_xq, xq_src = xq_cnt, "命令行"
            if eff_xq is None:
                c_xq, c_dt = _lookup_1to2_cache_xq(str(quote.get("code", "")))
                if c_xq is not None:
                    eff_xq = c_xq
                    xq_src = f"1to2缓存@{c_dt}"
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
            hints.append(f"[s_1to2 一进二 V20] {m1_msg}")
        elif k == "s_2to3":
            p92 = round(prev_c * 1.092, 2) if prev_c > 0 else 0.0
            p85 = round(prev_c * 1.085, 2) if prev_c > 0 else 0.0
            p65 = round(prev_c * 1.065, 2) if prev_c > 0 else 0.0
            cur_pct_23 = ((now_p / prev_c - 1.0) * 100.0) if (prev_c > 0.0 and now_p > 0.0) else float(quote.get("pct", 0.0))
            guard_cond = (prev_c > 0) and (high_p >= p85) and (now_p <= p65) and (not is_zt_now)
            guard_alert = guard_cond and (eff_hm >= 1345)
            guard_pre1345 = guard_cond and (eff_hm < 1345)

            if (sealed_board is False) and (eff_hold_day == 1) and (not is_zt_now) and (not is_dt_locked):
                if eff_hm >= 1030 and eff_streak >= 4 and (vwap_p <= 0.0 or now_p < vwap_p):
                    vw_disp = f"{vwap_p:.2f}" if vwap_p > 0.0 else "VWAP"
                    hints.append(
                        f"🚨[V23.2 二进三 未封涨停10:30连破均价先撤] 买日未封死且连续{eff_streak}根5m破均价({now_p:.2f}<{vw_disp}) -> 立即先撤！"
                    )
                elif eff_hm < 1030 and eff_streak >= 4 and (vwap_p <= 0.0 or now_p < vwap_p):
                    hints.append(
                        f"⏳[V23.2 二进三 10:30前连破均价观察] 买日未封死已连破{eff_streak}根5m均价，待10:30校验"
                    )

            if (not is_zt_now) and (not is_dt_locked) and eff_hm >= 1330 and eff_streak >= 3 and cur_pct_23 <= -2.0 + 1e-6:
                if vwap_p <= 0.0 or now_p < vwap_p:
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
                f"[s_pry 超跌撬板 V2.1] 实时CLV={clv:.3f}(收阳且>=0.70激活+3%兼免T+1弱斩) | "
                f"14:55跌1.5%弱斩线={weak_cut_px:.2f}元 | 离场: {rule['exit_rule']}"
            )
        elif k == "s_20cm":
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
                and (now_p < vwap_p)
            )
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
                f"[s_20cm_deepopen 20cm错杀 V23.2] {b_hint} | 午后锁盈监控(>=13:15峰值>=+8.0%回撤>=3.5pp破VWAP={vw_s20} | 当前峰+{day_pk_pct:.2f}%/回撤{dd_pp:.2f}pp) | 14:55收盘未成止盈则清仓 | inst_dt(机构净卖>2000万/20cm跌停>=3/10cm跌停>=20)压紧+7%并禁D3"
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
    txt = urllib.request.urlopen(req, timeout=2.5, context=SSL_CTX).read().decode("utf-8", "ignore")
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
    raw = urllib.request.urlopen(req, timeout=2.5).read().decode("gbk", "ignore")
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
    txt = urllib.request.urlopen(req, timeout=2.5, context=SSL_CTX).read().decode("utf-8", "ignore")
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
    data = json.loads(urllib.request.urlopen(req, timeout=2.5, context=SSL_CTX).read().decode("utf-8", "ignore"))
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
) -> dict:
    """计算连续 1..max_days 个交易日内（含目标日当天）触发 target_dev (1.00 或 2.00) 的最紧价格。
    past_closes 为目标日之前的历史收盘序列（按日期升序，past_closes[-1] 为目标日前一交易日收盘）。
    若窗口长度 k 天（含目标日），则基准日为 past_closes[-k]！
    """
    best = None
    limit_k = min(max_days, len(past_closes))
    for k in range(1, limit_k + 1):
        b_day, b_close = past_closes[-k]
        b_idx = idx_map.get(b_day)
        if not b_idx or b_close <= 0:
            continue
        idx_chg = idx_ref / b_idx - 1.0
        p_hard = b_close * (1.0 + target_dev + idx_chg)
        if best is None or p_hard < best["p_hard"]:
            p_98 = b_close * (1.0 + (target_dev - 0.02) + idx_chg)
            p_93 = b_close * (1.0 + (target_dev - 0.07) + idx_chg)
            best = {
                "window_days": k,
                "base_day": b_day,
                "base_close": round(b_close, 2),
                "idx_chg_pct": round(idx_chg * 100.0, 2),
                "p_93": round(p_93, 2),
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

    today_10d = calc_window_threshold(past_stk, idx_map, idx_now, 10, 1.00, prev_c)
    today_30d = calc_window_threshold(past_stk, idx_map, idx_now, 30, 2.00, prev_c)

    past_for_tmr = past_stk + [(live_day_fmt or "TODAY", now_p)]
    idx_map_tmr = dict(idx_map)
    idx_map_tmr[live_day_fmt or "TODAY"] = idx_now
    tmr_10d = calc_window_threshold(past_for_tmr, idx_map_tmr, idx_now, 10, 1.00, now_p)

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
        )
    return res


def fmt_pct(val: float) -> str:
    if val > 0:
        return f"正{val:.2f}%"
    if val < 0:
        return f"负{abs(val):.2f}%"
    return "0.00%"


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="A股盘中1秒异动与竞价只读核查")
    ap.add_argument("tickers", nargs="+", help="股票代码，如 600838 000678")
    ap.add_argument("--json", action="store_true", help="输出JSON")
    ap.add_argument("--strategy", type=str, default="", help="附加策略盘中盯盘与撤单提醒: s_high/s_3to4/s_1to2/s_2to3/s_pry/s_20cm/s_4to5/all")
    ap.add_argument("--xq-cnt", type=int, default=None, help="可选：s_1to2 D1~D3 09:25前雪球帖数，用于判定暗牌豁免")
    ap.add_argument("--d2-seal-ratio", type=float, default=None, help="可选：s_1to2 D2封成比 (如0.18)，用于判定暗牌豁免")
    ap.add_argument("--sealed-board", type=str, default="", choices=["", "yes", "no"], help="可选：s_2to3 前日是否封死三板 (yes/no)")
    ap.add_argument("--risk7-cnt", type=int, default=None, help="可选：s_3to4 V23.2 7项风险因子命中数")
    ap.add_argument("--hold-day", type=int, default=1, help="可选：s_2to3 持仓天数 (买日次日=1)")
    ap.add_argument("--reopen-cnt", type=int, default=None, help="可选：覆盖5m二次炸板次数")
    ap.add_argument("--vwap-streak", type=int, default=None, help="可选：覆盖5m连续破VWAP根数")
    ap.add_argument("--now-hm", type=int, default=None, help="可选：覆盖当前HHMM时间(如1320)")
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

        quotes = fut_quotes.result()
        for sym, fut in fut_klines.items():
            try:
                klines[sym] = fut.result()
            except Exception:
                klines[sym] = []
        for sym, fut in fut_5m.items():
            try:
                klines_5m[sym] = fut.result()
            except Exception:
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
        )
        for c in codes
    ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if args.json:
        print(json.dumps({"elapsed_ms": round(elapsed_ms, 1), "results": results}, ensure_ascii=False, indent=2))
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
    print(f"[耗时 {elapsed_ms:.0f} 毫秒 · 纯只读]")


if __name__ == "__main__":
    main()
