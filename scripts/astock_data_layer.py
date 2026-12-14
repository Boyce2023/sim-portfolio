# /// script
# requires-python = ">=3.11"
# dependencies = ["requests>=2.31"]
# ///
"""
A股数据底层 — 唯一合法的A股行情数据入口

所有A股脚本、所有ad-hoc分析、所有agent扫描，获取A股数据必须经过这里。
yfinance已淘汰，本模块在import时自动安装拦截器。

数据源层级:
  1. push2delay.eastmoney.com HTTPS (主源, 5,861只, 59页30秒)
  2. akshare stock_zh_a_spot_em() (备源, 5,500+只, 3秒)
  3. baostock (验证源, 5,494只无北交所, 逐只查询)
  4. 腾讯 qt.gtimg.cn (批量收盘价, ~4,800只)

禁止:
  - yfinance获取A股行情 (慢+无北交所+社区2025年9月宣判死亡)
  - 网易财经API (全域502已死)
  - tushare免费tier (额度不够)
  - 北交所官方API (全线停用)

v1.0 | 2026-06-09 | 根因: Claude反复用yfinance做A股扫描，数据漏一半
"""

from __future__ import annotations

# ⛔彻底根治东财被代理软件劫持(2026-07-01): 用户机器有代理软件(Clash/Surge类)把eastmoney的DNS
# 劫持到198.18.2.75虚拟IP+代理规则挡截,走代理必ProxyError;设NO_PROXY绕代理直连东财(实测返回200)。
# 必须在import requests/akshare之前设。此后所有走本模块的东财接口不再被挡,不用绕腾讯兜底。
import os as _os
_os.environ.setdefault('NO_PROXY', '*')
_os.environ.setdefault('no_proxy', '*')

import importlib.abc
import importlib.util
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone, timedelta
from typing import Any

_direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

TZ_BEIJING = timezone(timedelta(hours=8))

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# §0 A股Ticker识别
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_CN_SUFFIXES = ('.SS', '.SZ', '.BJ', '.SH')
_CN_PREFIXES = ('60', '00', '30', '68', '8', '4', '9', '50', '51', '52', '56', '58', '159')



# ══ 涨停判定 — 一律走 astock_rules, 不再硬编码 (2026-09-08) ══
# ⛔病因: 原实现 `9.9 <= pct < 19.9` 当10cm涨停 / `pct >= 19.9` 当20cm涨停, 只看涨幅不看板块。
#   后果: ①创业板/科创板涨10%被算成涨停(它们要20%) —— 这正是我09-08早上批评扫描agent
#   "把中际旭创+10.38%当涨停"的同一个错, 而它就在我自己的数据层里
#   ②北交所30%完全没覆盖 ③ST不区分(2026-07-06前主板ST是5%)。
def _lim_pct_of(s):
    """该股当日涨跌幅限制(百分数)。取不到返回None。"""
    try:
        import astock_rules as _R
    except Exception:
        return None
    code = str(s.get('code') or '')[-6:]
    if not code: return None
    name = str(s.get('name') or '')
    is_st = name.upper().startswith(('ST', '*ST')) or 'ST' in name[:4].upper()
    p = _R.price_limit_pct(code, is_st=is_st)
    return None if p is None else p * 100

def _is_limit_up(s, tol=0.15):
    pct = s.get('change_pct'); lim = _lim_pct_of(s)
    return pct is not None and lim is not None and pct >= lim - tol

def _is_limit_down(s, tol=0.15):
    pct = s.get('change_pct'); lim = _lim_pct_of(s)
    return pct is not None and lim is not None and pct <= -(lim - tol)


def is_cn_ticker(ticker: str) -> bool:
    """判断一个ticker是否为A股。支持 600519 / 600519.SS / 600519.SH 等格式。"""
    t = ticker.strip().upper()
    for sfx in _CN_SUFFIXES:
        if t.endswith(sfx):
            return True
    bare = t.split('.')[0]
    if bare.isdigit() and len(bare) == 6:
        return any(bare.startswith(p) for p in _CN_PREFIXES)
    return False


def bare_code(ticker: str) -> str:
    """提取6位纯数字代码: '600519.SS' → '600519', '600519' → '600519'"""
    t = ticker.strip().upper()
    code = t.split('.')[0]
    for pfx in ('SH', 'SZ', 'BJ'):
        if code.startswith(pfx) and len(code) > 2 and code[2:].isdigit():
            return code[2:]
    return code


def _cn_exchange_prefix(code: str) -> str:
    """统一A股/ETF交易所前缀映射: 沪sh(6/50/51/52/56/58/900), 北bj(4/8/92), 深sz(0/1/2/3/159)。"""
    c = bare_code(str(code))
    if c.startswith(('4', '8', '92')):
        return 'bj'
    if c.startswith(('6', '50', '51', '52', '56', '58', '900')):
        return 'sh'
    if c.startswith(('0', '1', '2', '3', '159')):
        return 'sz'
    return 'sh'


def to_secid(ticker: str) -> str:
    """转Eastmoney secid: 沪(6/50/51/52/56/58/900)→1., 深/北→0."""
    code = bare_code(ticker)
    return f'1.{code}' if _cn_exchange_prefix(code) == 'sh' else f'0.{code}'


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# §1 Eastmoney push2delay — 主源
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_EM_BASE = 'https://push2delay.eastmoney.com/api/qt'
# ⛔f100=所属行业(2026-09-16加): 原字段表没请求它, 于是 get_full_market 返回的
#   5915 只全部没有行业字段, 调仓时"板块主线"这一栏永远是未知 —— 不是市场没数据,
#   是我们从来没要过。实测 clist 带 f100 可正常返回(专用设备/化学制药/半导体)。
_EM_FIELDS_LIST = 'f2,f3,f4,f5,f6,f7,f8,f9,f12,f13,f14,f15,f16,f17,f18,f20,f21,f23,f24,f25,f62,f100'
_EM_UA = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36',
    'Referer': 'https://quote.eastmoney.com/',
}


def _em_request(url: str, timeout: int = 15) -> dict:
    """发送Eastmoney API请求，走共享护栏与完整浏览器头，返回JSON。"""
    try:
        from crawler_http_client import GuardedHttpSession
        with GuardedHttpSession(domain='push2delay.eastmoney.com', timeout=(6.0, float(timeout)), default_headers=_EM_UA) as sess:
            resp = sess.get(url, expect_json=True)
            resp.raise_for_status()
            return resp.json()
    except ImportError:
        req = urllib.request.Request(url, headers=_EM_UA)
        with _direct_opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read())


def get_tradable_market(**kw) -> list[dict]:
    """只返回当日有行情的可交易标的(price 非空)。

    2026-09-18 加: get_full_market 返回 5917 只, 其中 710 只是退市/长期停牌的死票
    (920开头北交所停牌 351 只, 以及 PT金田A / 国华退 / 神城A退 / *ST深天 等),
    它们的 price 与 change_pct 全为 None。本地日线库当日真实可交易池是 5207 只。
    ⛔凡是拿 len(get_full_market()) 当"全市场"分母的计算都会被稀释约 12%,
    涨跌家数比、涨停占比这类市场宽度指标首当其冲, 而它们正是判断市场阶段的输入。
    """
    return [r for r in get_full_market(**kw)
            if r.get('price') is not None and r.get('price') == r.get('price')]


def get_full_market(sort_by: str = 'f3', descending: bool = True,
                    max_pages: int = 60, page_size: int = 100) -> list[dict]:
    """
    全量A股行情扫描 — push2delay.eastmoney.com

    返回 list[dict], 每个dict包含:
      code, name, price, change_pct, change_amt, volume(手), turnover(亿),
      turnover_rate(%), pe, high, low, open, prev_close, market_cap(亿),
      circulating_cap(亿), amplitude(%), market(0=深/1=沪)

    默认按涨幅降序。覆盖5,861只(含北交所)。
    """
    # 2026-09-18 修翻页错位: 原实现按 fid=f3(涨幅)排序翻页, 而盘中涨幅每秒在变,
    #   翻到第20页时第3页的票可能已涨上去挤进前几页, 于是同一只被抓两次;
    #   被它挤下去的那只则一次都抓不到。实测返回5917行/去重仅4357个代码/缺802只,
    #   其中9只被抓了4次。重复与缺失不是两个bug, 是同一个bug的两面。
    #   修法: 翻页阶段一律按 f12(代码)排序, 该字段盘中不变, 分页天然稳定;
    #   调用方要的排序在本地做, 不依赖服务端。另加按 code 去重与覆盖率断言。
    _paging_fid = 'f12'
    all_items: list[dict] = []
    _seen: set = set()
    po = 0 if descending else 1

    for page in range(1, max_pages + 1):
        url = (
            f'{_EM_BASE}/clist/get?pn={page}&pz={page_size}&po={po}&np=1'
            f'&ut=bd1d9ddb04089700cf9c27f6f7426281&fltt=2&invt=2'
            f'&fid={_paging_fid}&fs=m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048'
            f'&fields={_EM_FIELDS_LIST}'
        )
        try:
            data = _em_request(url)
            diff = data.get('data')
            if diff is None:
                break
            items = diff.get('diff', [])
            if not items:
                break
            # 按代码去重: 翻页稳定后理论上不会重复, 但保留兜底并统计
            for it in items:
                c = it.get('f12')
                if c is not None and c in _seen:
                    continue
                if c is not None:
                    _seen.add(c)
                all_items.append(it)
        except Exception as e:
            print(f'[astock_data_layer] page {page} failed: {e}', file=sys.stderr)
            break
        if page % 20 == 0:
            time.sleep(0.5)

    out = [_parse_em_item(item) for item in all_items]
    # 覆盖率断言与腾讯批量兜底(2026-10-21 #115): 东财 push2delay 断连或分页残缺(<4800只)时自动切腾讯 qt.gtimg 分批拉全市场
    if len(out) < 4800:
        print(f'[astock_data_layer] ⛔Eastmoney get_full_market 仅取到 {len(out)} 只(<4800), 自动切换腾讯批量全市场兜底...', file=sys.stderr)
        tc_out = _fallback_full_market_tencent()
        if len(tc_out) >= len(out):
            out = tc_out
    if len(out) < 4800:
        print(f'[astock_data_layer] ⛔get_full_market 只取到 {len(out)} 只(常态5100+), '
              f'疑似分页中断或数据源异常, 调用方不应把它当作全市场', file=sys.stderr)
    # 按调用方要求的字段在本地排序(服务端只负责稳定翻页)
    _key = {'f3': 'change_pct', 'f12': 'code', 'f20': 'market_cap',
            'f21': 'circulating_cap', 'f6': 'turnover'}.get(sort_by)
    if _key:
        # ⛔2026-09-18 二次修: 上一版写成 (is None, value) 配 reverse=True,
        #   而 True>False, 于是 None 被排到降序榜首, 取"涨幅前N名"会全是停牌无成交的票。
        #   正确做法是把缺失值固定压到末尾, 与排序方向无关。
        _inf = float('-inf') if descending else float('inf')
        out.sort(key=lambda r: (r.get(_key) if isinstance(r.get(_key), (int, float))
                                and r.get(_key) == r.get(_key) else _inf),
                 reverse=descending)
    return out


def get_batch_prices(tickers: list[str]) -> dict[str, dict]:
    """
    批量获取指定A股价格 — push2delay.eastmoney.com ulist接口

    输入: ['600519', '002371', '688072'] 或 ['600519.SS', ...]
    返回: {code: {price, prev_close, change_pct, name, source, ...}}
    """
    if not tickers:
        return {}

    codes = [bare_code(t) for t in tickers]
    now_ts = datetime.now(TZ_BEIJING).isoformat()
    results: dict[str, dict] = {}
    chunk_size = 80

    for i in range(0, len(codes), chunk_size):
        chunk = codes[i:i + chunk_size]
        secids = ','.join(to_secid(c) for c in chunk)
        url = (
            f'{_EM_BASE}/ulist.np/get'
            f'?ut=bd1d9ddb04089700cf9c27f6f7426281&fltt=2&invt=2'
            f'&fields=f2,f3,f4,f5,f6,f7,f8,f9,f12,f13,f14,f15,f16,f17,f18,f20,f21,f23'
            f'&secids={secids}'
        )
        try:
            data = _em_request(url) or {}
            diff_obj = data.get('data')
            items = (diff_obj.get('diff') if isinstance(diff_obj, dict) else None) or []
            for item in items:
                code = str(item.get('f12', ''))
                if not code:
                    continue
                parsed = _parse_em_item(item)
                parsed['source'] = 'eastmoney'
                parsed['timestamp'] = now_ts
                results[code] = parsed
        except Exception as e:
            for c in chunk:
                results.setdefault(c, {'price': None, 'error': str(e), 'source': 'eastmoney', 'timestamp': now_ts})

    missing = [c for c in codes if c not in results or results[c].get('price') is None]
    if missing:
        for c in missing:
            results[c] = _fallback_single(c)

    return results


def get_single_price(ticker: str) -> dict:
    """获取单只A股价格。"""
    result = get_batch_prices([ticker])
    code = bare_code(ticker)
    return result.get(code, {'price': None, 'error': 'not found'})


def get_market_stats(stocks: list[dict] | None = None) -> dict:
    """
    市场统计 — 从全量数据计算。
    如果传入stocks则直接计算，否则自动调get_full_market()。

    返回: {total, up, down, flat, limit_up_10, limit_up_20, limit_down, turnover_trillion, ...}
    """
    if stocks is None:
        stocks = get_full_market()

    up = sum(1 for s in stocks if s.get('change_pct') is not None and s['change_pct'] > 0)
    down = sum(1 for s in stocks if s.get('change_pct') is not None and s['change_pct'] < 0)
    flat = len(stocks) - up - down

    # 按板块逐只判(创业板/科创板20% 北交所30% 主板10% ST按日期分段), 不再按涨幅一刀切
    _lu = [s for s in stocks if _is_limit_up(s)]
    limit_up_20 = sum(1 for s in _lu if (_lim_pct_of(s) or 0) >= 19.0)
    limit_up_10 = sum(1 for s in _lu if (_lim_pct_of(s) or 0) < 19.0)
    limit_down = sum(1 for s in stocks if _is_limit_down(s))

    total_turnover = sum(s.get('turnover', 0) for s in stocks)

    return {
        'total': len(stocks),
        'up': up,
        'down': down,
        'flat': flat,
        'limit_up_10': limit_up_10,
        'limit_up_20': limit_up_20,
        'limit_up_total': limit_up_10 + limit_up_20,
        'limit_down': limit_down,
        'turnover_billion': round(total_turnover, 1),
        'turnover_trillion': round(total_turnover / 10000, 2),
    }


def get_top_movers(n: int = 50, min_turnover: float = 0, min_market_cap: float = 0,
                   stocks: list[dict] | None = None) -> list[dict]:
    """
    涨幅TOP N (排除新股首日>100%)
    min_turnover: 最低成交额(亿)
    min_market_cap: 最低市值(亿)
    """
    if stocks is None:
        stocks = get_full_market()

    filtered = [
        s for s in stocks
        if s.get('change_pct') is not None
        and s['change_pct'] < 100
        and s.get('turnover', 0) >= min_turnover
        and s.get('market_cap', 0) >= min_market_cap
    ]
    filtered.sort(key=lambda x: -(x.get('change_pct') or 0))
    return filtered[:n]


def get_limit_up_stocks(stocks: list[dict] | None = None) -> dict[str, list[dict]]:
    """
    涨停股分类: {'20cm': [...], '10cm': [...]}
    """
    if stocks is None:
        stocks = get_full_market()

    result: dict[str, list[dict]] = {'20cm': [], '10cm': []}
    for s in stocks:
        pct = s.get('change_pct')
        if pct is None or pct >= 100:  # 排除新股首日
            continue
        if not _is_limit_up(s):
            continue
        lim = _lim_pct_of(s) or 10.0
        result['20cm' if lim >= 19.0 else '10cm'].append(s)

    for k in result:
        result[k].sort(key=lambda x: -(x.get('turnover') or 0))
    return result


def get_strong_movers(threshold: float = 5.0, min_turnover: float = 5.0,
                      min_market_cap: float = 100.0,
                      stocks: list[dict] | None = None) -> list[dict]:
    """
    强势股(涨幅≥threshold%, 不含涨停, 成交额≥min亿, 市值≥min亿)
    """
    if stocks is None:
        stocks = get_full_market()

    filtered = [
        s for s in stocks
        if s.get('change_pct') is not None
        and threshold <= s['change_pct'] and not _is_limit_up(s)   # 排除涨停按板块判, 非固定9.9
        and s.get('turnover', 0) >= min_turnover
        and s.get('market_cap', 0) >= min_market_cap
    ]
    filtered.sort(key=lambda x: -(x.get('change_pct') or 0))
    return filtered


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# §2 内部解析
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def _safe_float(val: Any) -> float | None:
    try:
        v = float(val)
        return v if v == v else None  # NaN check
    except (TypeError, ValueError):
        return None


def _parse_em_item(item: dict) -> dict:
    """解析Eastmoney API返回的单条记录。"""
    code = str(item.get('f12', ''))
    market = item.get('f13', 0)  # 0=深, 1=沪

    return {
        'code': code,
        'name': str(item.get('f14', '')),
        'price': _safe_float(item.get('f2')),
        'change_pct': _safe_float(item.get('f3')),
        'change_amt': _safe_float(item.get('f4')),
        'volume': _safe_float(item.get('f5')),       # 手
        'turnover': round((_safe_float(item.get('f6')) or 0) / 1e8, 2),  # 亿
        'turnover_rate': _safe_float(item.get('f8')),  # %
        'pe': _safe_float(item.get('f9')),
        'high': _safe_float(item.get('f15')),
        'low': _safe_float(item.get('f16')),
        'open': _safe_float(item.get('f17')),
        'prev_close': _safe_float(item.get('f18')),
        'market_cap': round((_safe_float(item.get('f20')) or 0) / 1e8, 1),  # 亿
        'circulating_cap': round((_safe_float(item.get('f21')) or 0) / 1e8, 1),  # 亿
        'amplitude': _safe_float(item.get('f7')),      # %
        'market': market,
        'suffix': '.SS' if (market == 1 or _cn_exchange_prefix(code) == 'sh') else '.SZ' if _cn_exchange_prefix(code) == 'sz' else '.BJ',
        'industry': str(item.get('f100') or '') or None,   # ⛔2026-09-16加, 见 _EM_FIELDS_LIST 注释
    }


def _fallback_single(code: str) -> dict:
    """单只股票备源: ①push2delay stock/get (按f59动态精度缩放) ②腾讯qt.gtimg。"""
    c6 = bare_code(code)
    secid = to_secid(c6)
    url = f'{_EM_BASE}/stock/get?secid={secid}&fields=f43,f44,f45,f46,f58,f59,f60,f170,f116,f117'
    now_ts = datetime.now(TZ_BEIJING).isoformat()
    try:
        data = _em_request(url) or {}
        d = data.get('data') or {}
        raw_price = _safe_float(d.get('f43'))
        if raw_price is not None and raw_price > 0:
            prec = int(_safe_float(d.get('f59')) or 2)
            scale = 10 ** prec
            price = round(raw_price / scale, prec)
            prev_raw = _safe_float(d.get('f60'))
            prev_close = round(prev_raw / scale, prec) if prev_raw and prev_raw > 0 else None
            high_raw = _safe_float(d.get('f44'))
            low_raw = _safe_float(d.get('f45'))
            open_raw = _safe_float(d.get('f46'))
            chg_raw = _safe_float(d.get('f170'))
            chg_pct = round(chg_raw / 100.0, 2) if chg_raw is not None else (
                round((price / prev_close - 1) * 100, 2) if prev_close else None
            )
            mkt_raw = _safe_float(d.get('f116'))
            flt_raw = _safe_float(d.get('f117'))
            mkt_cap = round(mkt_raw / 1e8, 1) if mkt_raw is not None else None
            flt_cap = round(flt_raw / 1e8, 1) if flt_raw is not None else None
            return {
                'code': c6,
                'name': str(d.get('f58') or ''),
                'price': price,
                'prev_close': prev_close,
                'change_pct': chg_pct,
                'open': round(open_raw / scale, prec) if open_raw and open_raw > 0 else None,
                'high': round(high_raw / scale, prec) if high_raw and high_raw > 0 else None,
                'low': round(low_raw / scale, prec) if low_raw and low_raw > 0 else None,
                'market_cap': mkt_cap,
                'float_market_cap': flt_cap,
                'circulating_cap': flt_cap,
                'source': 'eastmoney_single',
                'timestamp': now_ts,
            }
    except Exception:
        pass
    # ②腾讯兜底 (2026-06-16: EM被代理挡时仍能拿价+市值,禁yfinance)
    try:
        return _fallback_tencent(c6, now_ts)
    except Exception:
        pass
    return {'code': c6, 'price': None, 'error': 'all sources failed', 'timestamp': now_ts}


def _fallback_tencent(code: str, now_ts: str) -> dict:
    """腾讯qt.gtimg备源: f[3]=现价 f[44]=流通市值(亿) f[45]=总市值(亿)。内部一致(流通<=总),代理不挡。"""
    c6 = bare_code(code)
    pre = _cn_exchange_prefix(c6)
    with _direct_opener.open(f'http://qt.gtimg.cn/q={pre}{c6}', timeout=8) as resp:
        raw = resp.read().decode('gbk')
    f = raw.split('~')
    if len(f) < 46 or not f[3]:
        raise ValueError('tencent empty')
    prev = _safe_float(f[4])
    raw_price = _safe_float(f[3])
    price = raw_price if (raw_price is not None and raw_price > 0) else None
    chg = round((price / prev - 1) * 100, 2) if (price is not None and prev is not None and prev > 0) else None
    flt_cap = _safe_float(f[44])
    return {
        'code': c6, 'name': f[1], 'price': price, 'prev_close': prev,
        'change_pct': chg,
        'open': _safe_float(f[5]) if len(f) > 5 else None,
        'high': _safe_float(f[33]) if len(f) > 33 else None,
        'low': _safe_float(f[34]) if len(f) > 34 else None,
        'pe': _safe_float(f[39]) if len(f) > 39 and f[39] else None,
        'market_cap': _safe_float(f[45]),          # 总市值(亿)
        'float_market_cap': flt_cap,               # 流通市值(亿)
        'circulating_cap': flt_cap,                # 兼容旧字段名
        'source': 'tencent', 'timestamp': now_ts,
    }


def _fallback_full_market_tencent() -> list[dict]:
    """当 Eastmoney push2delay 断连时，用腾讯 qt.gtimg.cn 批量拉取全市场 5200+ 只行情（约 2~3 秒）。"""
    import os
    uni_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            'data', 'cn_hk_price_db', 'universe_codes.json')
    if not os.path.exists(uni_path):
        return []
    try:
        with open(uni_path, 'r', encoding='utf-8') as f:
            u = json.load(f)
        codes = u.get('codes', [])
        ind_map = u.get('industry', {})
    except Exception:
        return []
    out: list[dict] = []
    batch_size = 450
    for i in range(0, len(codes), batch_size):
        chunk = codes[i:i + batch_size]
        q_str = ','.join(_cn_exchange_prefix(c) + bare_code(c) for c in chunk)
        try:
            with _direct_opener.open(f'http://qt.gtimg.cn/q={q_str}', timeout=8) as resp:
                raw = resp.read().decode('gbk', errors='ignore')
        except Exception:
            continue
        for line in raw.strip().split(';'):
            if '~' not in line:
                continue
            f = line.split('~')
            if len(f) < 46 or not f[2] or not f[3]:
                continue
            c = str(f[2]).strip()
            price = _safe_float(f[3])
            prev = _safe_float(f[4])
            open_p = _safe_float(f[5])
            vol = _safe_float(f[6])
            chg_amt = _safe_float(f[31])
            chg_pct = _safe_float(f[32])
            high_p = _safe_float(f[33])
            low_p = _safe_float(f[34])
            amt_wan = _safe_float(f[37])  # 万元
            turn_rate = _safe_float(f[38])
            pe_val = _safe_float(f[39])
            amp_pct = _safe_float(f[43])
            circ_cap = _safe_float(f[44])
            mkt_cap = _safe_float(f[45])
            pre = _cn_exchange_prefix(c)
            mkt = 1 if pre == 'sh' else 0
            out.append({
                'code': c,
                'name': f[1],
                'price': price,
                'change_pct': chg_pct,
                'change_amt': chg_amt,
                'volume': vol,
                'turnover': round((amt_wan or 0) / 10000.0, 2),
                'turnover_rate': turn_rate,
                'pe': pe_val,
                'high': high_p,
                'low': low_p,
                'open': open_p,
                'prev_close': prev,
                'market_cap': round(mkt_cap or 0, 1),
                'circulating_cap': round(circ_cap or 0, 1),
                'amplitude': amp_pct,
                'market': mkt,
                'suffix': '.SS' if pre == 'sh' else '.SZ' if pre == 'sz' else '.BJ',
                'industry': ind_map.get(c),
                'source': 'tencent_batch',
            })
    return out


def get_index_quotes(codes: list[str] | None = None) -> dict[str, dict]:
    """指数实时行情(腾讯qt.gtimg源)。盘中EM push2/akshare指数接口常超时,此接口稳定不挡。
    codes如['sh000300','sz399006'],默认拉主要宽基指数。
    返回 {code: {name, price, prev_close, change_pct}}; 失败返回 {'_error': msg}。"""
    if codes is None:
        codes = ['sh000001', 'sz399001', 'sh000300', 'sz399006', 'sh000688']
    try:
        with _direct_opener.open('http://qt.gtimg.cn/q=' + ','.join(codes), timeout=8) as resp:
            raw = resp.read().decode('gbk')
    except Exception as e:
        return {'_error': str(e)}
    out = {}
    _parsed_any = False
    for line in raw.strip().split('\n'):
        if '=' not in line:
            continue
        key = line.split('=', 1)[0].strip()
        code = key[2:] if key.startswith('v_') else key
        f = line.split('=', 1)[1].strip().strip('";').split('~')
        if len(f) < 5 or not f[3]:
            continue
        _parsed_any = True
        price, prev = _safe_float(f[3]), _safe_float(f[4])
        out[code] = {
            'name': f[1], 'price': price, 'prev_close': prev,
            'change_pct': round((price / prev - 1) * 100, 2) if prev else None,
            'source': 'tencent',
        }
    # ⛔2026-09-16: 拿到响应却一行都没解析出来 = 故障, 不许降级成空dict静默成功。
    #   实证: 传了不带交易所前缀的 ['000300','399001'] 时, 每行都被上面 continue 掉,
    #   函数返回 {} 且无 _error, 调用方完全看不出失败(12:00调仓的指数栏因此空了一轮)。
    if not _parsed_any:
        return {'_error': f'响应已收到但无一行可解析(共{len(raw)}字节); '
                          f'最常见原因是代码缺交易所前缀, 应传 sh000300/sz399001 形式, '
                          f'实际传入 {codes}'}
    return out


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# §3 yfinance拦截器
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class _YFinanceBlockerFinder(importlib.abc.MetaPathFinder):
    """惰性 import hook: 仅在外部真正 import yfinance 时才加载并挂载 A 股拦截器。"""

    def __init__(self):
        self._in_find = False

    def find_spec(self, fullname, path, target=None):
        if fullname != 'yfinance' or self._in_find:
            return None
        self._in_find = True
        try:
            real_spec = importlib.util.find_spec('yfinance')
        finally:
            self._in_find = False
        if real_spec is None or real_spec.loader is None:
            return None
        real_loader = real_spec.loader
        if getattr(real_loader, '_yf_cn_patched', False):
            return real_spec

        class _PatchingLoader(importlib.abc.Loader):
            _yf_cn_patched = True

            def create_module(self, spec):
                if hasattr(real_loader, 'create_module'):
                    return real_loader.create_module(spec)
                return None

            def exec_module(self, module):
                real_loader.exec_module(module)
                YFinanceCNBlocker._patch_module(module)

            def get_resource_reader(self, name):
                if hasattr(real_loader, 'get_resource_reader'):
                    return real_loader.get_resource_reader(name)
                return None

        real_spec.loader = _PatchingLoader()
        return real_spec


class YFinanceCNBlocker:
    """
    yfinance拦截器: 检测到A股ticker自动报错并引导用这个模块。
    采用 sys.meta_path 惰性注册，import astock_data_layer 时绝不提前导入 yfinance。
    yfinance.Ticker('600519.SS')会抛异常；yfinance.Ticker('AAPL')不受影响。
    """

    @staticmethod
    def _patch_module(yf):
        if getattr(yf, '_cn_blocker_installed', False):
            return
        _original_ticker_init = yf.Ticker.__init__

        def _patched_init(self, ticker, *args, **kwargs):
            if is_cn_ticker(str(ticker)):
                raise RuntimeError(
                    f"\n{'='*60}\n"
                    f"⛔ A股数据禁止使用yfinance! ticker='{ticker}'\n"
                    f"\n"
                    f"正确用法:\n"
                    f"  from astock_data_layer import get_batch_prices, get_full_market\n"
                    f"  prices = get_batch_prices(['{bare_code(str(ticker))}'])\n"
                    f"\n"
                    f"数据源: push2delay.eastmoney.com (5,861只/30秒)\n"
                    f"yfinance已淘汰: 慢+无北交所+数据漏一半\n"
                    f"{'='*60}"
                )
            return _original_ticker_init(self, ticker, *args, **kwargs)

        yf.Ticker.__init__ = _patched_init
        _original_download = yf.download

        def _patched_download(tickers=None, *args, **kwargs):
            if tickers:
                ticker_list = tickers if isinstance(tickers, list) else [tickers]
                cn_found = [t for t in ticker_list if is_cn_ticker(str(t))]
                if cn_found:
                    raise RuntimeError(
                        f"\n{'='*60}\n"
                        f"⛔ A股数据禁止使用yfinance.download! 检测到A股ticker: {cn_found}\n"
                        f"\n"
                        f"正确用法:\n"
                        f"  from astock_data_layer import get_batch_prices\n"
                        f"  prices = get_batch_prices({[bare_code(str(t)) for t in cn_found]})\n"
                        f"{'='*60}"
                    )
            return _original_download(tickers, *args, **kwargs)

        yf.download = _patched_download
        yf._cn_blocker_installed = True

    @staticmethod
    def install():
        """安装惰性拦截器。仅在已导入或后续真正 import yfinance 时挂载。"""
        if 'yfinance' in sys.modules:
            YFinanceCNBlocker._patch_module(sys.modules['yfinance'])
            return
        if not any(isinstance(f, _YFinanceBlockerFinder) for f in sys.meta_path):
            sys.meta_path.insert(0, _YFinanceBlockerFinder())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# §4 自动安装 — import时生效
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

YFinanceCNBlocker.install()



# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# §4.5 真实流通市值与真实换手率（统一唯一口径：扣除前十大流通股东，严禁前四大）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

_TOP10_PIT_CACHE: dict | None = None
_TOP10_LIVE_CACHE: dict[str, dict] = {}
_PIT_TOP10_ALL_PATH = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
    'backtests_astock/sandbox_lab/grand_factor_matrix_20261112/pit_top10_all_codes.json',
)


def _load_pit_top10_cache() -> dict:
    global _TOP10_PIT_CACHE
    if _TOP10_PIT_CACHE is None:
        if _os.path.exists(_PIT_TOP10_ALL_PATH):
            with open(_PIT_TOP10_ALL_PATH, 'r', encoding='utf-8') as f:
                _TOP10_PIT_CACHE = json.load(f)
        else:
            _TOP10_PIT_CACHE = {}
    return _TOP10_PIT_CACHE


def get_top10_free_lock_pct(
    code: str,
    as_of_date: str | None = None,
    allow_live_fetch: bool = True,
) -> dict[str, Any]:
    """返回前十大流通股东合计持股占流通股比例（%）。严格全加前10名，严禁只加前4名或>=5%股东。"""
    c6 = bare_code(code)
    cache = _load_pit_top10_cache()
    recs = cache.get(c6) or []
    best = None
    if recs:
        valid = [
            x for x in recs
            if isinstance(x, (list, tuple)) and len(x) >= 3 and x[2] is not None
            and (as_of_date is None or str(x[0])[:10] <= as_of_date)
        ]
        if valid:
            # 强制取 x[2]（前十大流通股东合计），严禁取 x[3]（>=5% 大股东）
            best = max(valid, key=lambda x: (str(x[1])[:10], str(x[0])[:10]))
    if best is not None:
        pct = float(max(0.0, min(95.0, float(best[2]))))
        return {
            'code': c6, 'lock_top10_pct': round(pct, 2),
            'free_ratio': round(1.0 - pct / 100.0, 4),
            'notice_date': str(best[0])[:10], 'end_date': str(best[1])[:10],
            'method': 'exclude_top10_free_holders', 'source': 'pit_top10_cache',
        }
    if allow_live_fetch:
        if c6 in _TOP10_LIVE_CACHE:
            return _TOP10_LIVE_CACHE[c6]
        secu = _cn_exchange_prefix(c6).upper() + c6
        url = f'https://emweb.securities.eastmoney.com/PC_HSF10/ShareholderResearch/PageAjax?code={secu}'
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with _direct_opener.open(req, timeout=8) as r:
                d = json.loads(r.read().decode('utf-8'))
            sdltgd = d.get('sdltgd') or []
            if sdltgd:
                latest_ed = str(sdltgd[0].get('END_DATE') or '')[:10]
                rows = [x for x in sdltgd if str(x.get('END_DATE') or '')[:10] == latest_ed]
                pct = sum(float(x.get('FREE_HOLDNUM_RATIO') or 0.0) for x in rows[:10])
                pct = float(max(0.0, min(95.0, pct)))
                res = {
                    'code': c6, 'lock_top10_pct': round(pct, 2),
                    'free_ratio': round(1.0 - pct / 100.0, 4),
                    'notice_date': '', 'end_date': latest_ed,
                    'method': 'exclude_top10_free_holders', 'source': 'eastmoney_f10_sdltgd',
                }
                _TOP10_LIVE_CACHE[c6] = res
                return res
        except Exception as e:
            return {'code': c6, 'lock_top10_pct': None, 'free_ratio': None,
                    'method': 'exclude_top10_free_holders', 'error': str(e)}
    return {'code': c6, 'lock_top10_pct': None, 'free_ratio': None,
            'method': 'exclude_top10_free_holders', 'error': 'not_found'}


def calc_real_free_metrics(
    code: str,
    float_mv_yi: float,
    amt_yi: float | None = None,
    turn_pct: float | None = None,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """统一计算真实流通市值（亿）与真实换手率（%）：永远扣除前十大流通股东，严禁前四大。"""
    info = get_top10_free_lock_pct(code, as_of_date=as_of_date)
    lock_pct = info.get('lock_top10_pct')
    if lock_pct is None or float_mv_yi <= 0:
        return {**info, 'float_mv_yi': float_mv_yi, 'real_free_mcap_yi': None, 'real_turn_pct': None}
    free_ratio = 1.0 - lock_pct / 100.0
    rfm = round(float_mv_yi * free_ratio, 2)
    rturn = None
    if amt_yi is not None and rfm > 0:
        rturn = round(float(amt_yi) / rfm * 100.0, 2)
    elif turn_pct is not None and free_ratio > 0:
        rturn = round(float(turn_pct) / free_ratio, 2)
    return {
        **info,
        'float_mv_yi': round(float(float_mv_yi), 2),
        'real_free_mcap_yi': rfm,
        'real_turn_pct': rturn,
    }

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# §5 CLI — 直接运行时做市场扫描
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='A股数据底层 — Eastmoney数据源')
    parser.add_argument('--scan', action='store_true', help='全量市场扫描')
    parser.add_argument('--top', type=int, default=30, help='显示涨幅TOP N')
    parser.add_argument('--tickers', nargs='+', help='查询指定股票: --tickers 600519 002371')
    parser.add_argument('--stats', action='store_true', help='只显示市场统计')
    parser.add_argument('--limit-up', action='store_true', help='涨停板列表')
    parser.add_argument('--strong', action='store_true', help='强势股(+5%~+9.9%)')
    parser.add_argument('--min-turnover', type=float, default=0, help='最低成交额(亿)')
    parser.add_argument('--min-cap', type=float, default=0, help='最低市值(亿)')
    parser.add_argument('--test-blocker', action='store_true', help='测试yfinance拦截器')
    parser.add_argument('--index', nargs='*', default=None, help='指数实时行情(腾讯源): --index 或 --index sh000300 sz399006')
    parser.add_argument('--top10', nargs='+', help='查询前十大流通股东锁仓与真实流通市值/换手: --top10 000536 603232')
    args = parser.parse_args()

    if args.top10:
        quotes = get_batch_prices(args.top10)
        for c in args.top10:
            c6 = bare_code(c)
            q = quotes.get(c6) or {}
            fmv = float(q.get('circulating_cap') or 0.0)
            amt = float(q.get('turnover') or 0.0)
            tr = q.get('turnover_rate')
            m = calc_real_free_metrics(c6, fmv, amt_yi=(amt if amt > 0 else None), turn_pct=(float(tr) if tr else None))
            print(f"  {c6} {q.get('name','?'):6s} | 流通{fmv:.2f}亿 | 前10锁仓={m.get('lock_top10_pct')}%({m.get('end_date','')}) | 真流通={m.get('real_free_mcap_yi')}亿 | 额={amt:.2f}亿 | 真换手={m.get('real_turn_pct')}%")
        raise SystemExit(0)

    if args.index is not None:
        idx = get_index_quotes(args.index or None)
        if '_error' in idx:
            print(f'指数获取失败: {idx["_error"]}')
        else:
            print('=== 指数实时(腾讯源) ===')
            for c, d in idx.items():
                print(f"  {d['name']}({c}): {d['price']:.2f}  {d['change_pct']:+.2f}%")
        raise SystemExit(0)

    if args.test_blocker:
        print('测试yfinance拦截器...')
        try:
            import yfinance as yf
            yf.Ticker('600519.SS')
            print('❌ 拦截失败!')
        except RuntimeError as e:
            print(f'✅ 拦截成功:\n{e}')
        try:
            import yfinance as yf
            yf.Ticker('AAPL')
            print('✅ 美股不受影响')
        except RuntimeError:
            print('❌ 美股被误拦!')
        sys.exit(0)

    if args.tickers:
        print(f'查询 {len(args.tickers)} 只...')
        results = get_batch_prices(args.tickers)
        for code, data in results.items():
            if data.get('price'):
                print(f"  {data.get('name','?'):8s} {code} | ¥{data['price']:.2f} | "
                      f"{data.get('change_pct',0):+.2f}%")
            else:
                print(f"  {code}: {data.get('error', 'no data')}")
        sys.exit(0)

    print('正在获取全量A股数据 (push2delay.eastmoney.com)...')
    t0 = time.time()
    stocks = get_full_market()
    elapsed = time.time() - t0
    print(f'获取完成: {len(stocks)} 只, 耗时 {elapsed:.1f}秒\n')

    stats = get_market_stats(stocks)
    print(f"{'='*60}")
    print(f"  A股全量统计 | {datetime.now(TZ_BEIJING).strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*60}")
    print(f"  总数: {stats['total']} | 涨: {stats['up']} | 跌: {stats['down']} | 平: {stats['flat']}")
    print(f"  涨停: {stats['limit_up_total']} (20cm: {stats['limit_up_20']} + 10cm: {stats['limit_up_10']}) | 跌停: {stats['limit_down']}")
    print(f"  成交额: {stats['turnover_trillion']}万亿")
    print()

    if args.stats:
        sys.exit(0)

    if args.limit_up:
        limits = get_limit_up_stocks(stocks)
        print(f"=== 20cm涨停 ({len(limits['20cm'])}只) ===")
        for i, s in enumerate(limits['20cm'][:30]):
            print(f"  {i+1:2d}. {s['name']:10s} {s['code']:6s} | ¥{s['price'] or 0:>8.2f} | "
                  f"{s.get('change_pct',0):>+7.2f}% | 成交{s['turnover']:>6.1f}亿 | 市值{s['market_cap']:>7.0f}亿")
        print(f"\n=== 10cm涨停 ({len(limits['10cm'])}只, TOP30) ===")
        for i, s in enumerate(limits['10cm'][:30]):
            print(f"  {i+1:2d}. {s['name']:10s} {s['code']:6s} | ¥{s['price'] or 0:>8.2f} | "
                  f"{s.get('change_pct',0):>+7.2f}% | 成交{s['turnover']:>6.1f}亿 | 市值{s['market_cap']:>7.0f}亿")
        sys.exit(0)

    if args.strong:
        strong = get_strong_movers(
            min_turnover=args.min_turnover or 5.0,
            min_market_cap=args.min_cap or 100.0,
            stocks=stocks,
        )
        print(f"=== 强势股 +5%~+9.9% ({len(strong)}只, 成交>={args.min_turnover or 5}亿, 市值>={args.min_cap or 100}亿) ===")
        for i, s in enumerate(strong[:40]):
            print(f"  {i+1:2d}. {s['name']:10s} {s['code']:6s} | ¥{s['price'] or 0:>8.2f} | "
                  f"{s.get('change_pct',0):>+7.2f}% | 成交{s['turnover']:>6.1f}亿 | 市值{s['market_cap']:>7.0f}亿")
        sys.exit(0)

    # Default: top movers
    top = get_top_movers(
        n=args.top,
        min_turnover=args.min_turnover,
        min_market_cap=args.min_cap,
        stocks=stocks,
    )
    print(f"=== 涨幅TOP{args.top} ===")
    for i, s in enumerate(top):
        print(f"  {i+1:2d}. {s['name']:10s} {s['code']:6s} | ¥{s['price'] or 0:>8.2f} | "
              f"{s.get('change_pct',0):>+7.2f}% | 成交{s['turnover']:>6.1f}亿 | 市值{s['market_cap']:>7.0f}亿")
