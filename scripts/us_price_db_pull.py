#!/usr/bin/env python3
"""美股长期价格库 拉取/增量更新。库在 data/us_price_db/, 口径见 manifest.json 与 README.html。

用法:
  python3 us_price_db_pull.py                 # 全量重拉 universe.csv 里的全部(约3.4分钟)
  python3 us_price_db_pull.py --incremental   # 每只读末日, 只拉末日+1至今, 追加去重
  python3 us_price_db_pull.py --tickers AAPL MSFT   # 只拉指定几只(全量)

⛔口径: auto_adjust=False 六列全存; close是拆股调整, adj_close是拆股+分红。收益率用adj_close。
⛔幸存者偏差: 名单按09-08市值筛, 退市股不在, yfinance也拉不到退市股(13/13实测为空)。见manifest。
⛔故障不得降级: 异常必须打印; 整批全失败即熔断退出3; 失败清单进manifest.failed。
  (首版 except 吞异常, 480只全失败还在跑, 根因缺pyarrow, 09-09踩过)
"""
import warnings; warnings.filterwarnings('ignore')
import json, time, os, sys, argparse, resource, socket, threading, logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd, requests, yfinance as yf
try:
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if _soft < 4096:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(4096, _hard), _hard))
except Exception:
    pass

def _ensure_local_proxy() -> None:
    """launchd 无环境代理时自动探测本地 1082 代理端口"""
    if os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy'):
        return
    try:
        with socket.create_connection(('127.0.0.1', 1082), timeout=0.5):
            for k in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
                os.environ[k] = 'http://127.0.0.1:1082'
            os.environ.setdefault('NO_PROXY', 'localhost,127.0.0.1')
    except OSError:
        pass

_ensure_local_proxy()

HERE=os.path.dirname(os.path.abspath(__file__))
DATA_DIR=os.path.join(os.path.dirname(HERE),'data')
OUT=os.path.join(DATA_DIR,'us_price_db')
PR=os.path.join(OUT,'prices')
DELISTED_REGISTRY_PATH=os.path.join(DATA_DIR,'us_delisted_or_halted_registry.json')
PORTFOLIO_STATE_PATH=os.path.join(os.path.dirname(HERE),'portfolio_state.json')
os.makedirs(PR,exist_ok=True)

_YF_RESET_LOCK=threading.Lock()
_YF_RESET_LAST_TS=0.0
_YF_RESET_GEN=0

def _get_yf_reset_gen() -> int:
    with _YF_RESET_LOCK:
        return _YF_RESET_GEN

def _is_yf_401(exc: Exception) -> bool:
    code = getattr(getattr(exc, 'response', None), 'status_code', None)
    msg = str(exc)
    return code == 401 or '401' in msg or 'Unauthorized' in msg or 'Invalid Crumb' in msg

def _reset_yf_session(expected_gen: int | None = None, cooldown_s: float = 5.0) -> bool:
    global _YF_RESET_LAST_TS, _YF_RESET_GEN
    with _YF_RESET_LOCK:
        now = time.monotonic()
        if expected_gen is not None and _YF_RESET_GEN != expected_gen:
            return False
        if (now - _YF_RESET_LAST_TS) < cooldown_s:
            return False
        try:
            import yfinance.cache as yc
            cc = yc.get_cookie_cache()
            for k in ('curlCffi', 'basic', 'csrf'):
                cc.store(k, None)
        except Exception:
            pass
        try:
            import yfinance.data as yd
            d = yd.YfData()
            with d._cookie_lock:
                d._crumb = None
                d._cookie = None
                d._cookie_strategy = 'basic'
                from yfinance.config import YfConfig as _Yc
                new_sess = yd.new_session()
                if _Yc.network.proxy is not None:
                    new_sess.proxies = _Yc.network.proxy
                d._session = new_sess
        except Exception:
            pass
        _YF_RESET_LAST_TS = time.monotonic()
        _YF_RESET_GEN += 1
        return True

class _Yf401LogWatch(logging.Handler):
    def __init__(self):
        super().__init__()
        self.saw_401 = False
    def emit(self, record):
        msg = str(record.getMessage())
        if '401' in msg or 'Unauthorized' in msg or 'Invalid Crumb' in msg:
            self.saw_401 = True

def _atomic_to_parquet(df: pd.DataFrame, path: str, **kwargs) -> None:
    tmp = f'{path}.tmp.{os.getpid()}'
    try:
        df.to_parquet(tmp, **kwargs)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

def _atomic_dump_json(obj, path: str, indent: int = 1) -> None:
    tmp = f'{path}.tmp.{os.getpid()}'
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass

def _load_delisted_or_halted_tickers() -> set:
    if not os.path.exists(DELISTED_REGISTRY_PATH):
        return set()
    try:
        with open(DELISTED_REGISTRY_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        tks = data.get('tickers', {})
        if isinstance(tks, dict):
            return {str(k).upper() for k in tks.keys()}
        if isinstance(tks, list):
            return {str(k).upper() for k in tks}
        return set()
    except Exception:
        return set()

ap=argparse.ArgumentParser()
ap.add_argument('--incremental',action='store_true',help='只拉每只末日之后的, 追加')
ap.add_argument('--tickers',nargs='*',help='只拉这几只')
ap.add_argument('--batch',type=int,default=80)
ap.add_argument('--lookback',type=int,default=7,help='增量模式从最后一个有效收盘日往回多少天重拉, 用来覆盖数据源事后的修正')
ap.add_argument('--start',default='2015-01-01',help='全量模式起点')
ap.add_argument('--merge',action='store_true',help='拉完后重新合并 all_daily.parquet')
ap.add_argument('--merge-only',action='store_true',help='跳过拉取，仅用 Polars 流式合并 all_daily.parquet')
ap.add_argument('--merge-out',default='',help='可选：自定义合并输出路径（默认 all_daily.parquet）')
args=ap.parse_args()

def _load_active_us_holdings() -> list:
    if not os.path.exists(PORTFOLIO_STATE_PATH):
        return []
    try:
        with open(PORTFOLIO_STATE_PATH, 'r', encoding='utf-8') as f:
            ps = json.load(f)
        pos = ps.get('accounts', {}).get('us', {}).get('positions', [])
        out = []
        for p in pos:
            if not isinstance(p, dict):
                continue
            tk_ = str(p.get('ticker') or '').strip().upper()
            sh = float(p.get('shares') or 0)
            if tk_ and sh > 0 and tk_ not in out:
                out.append(tk_)
        return out
    except Exception:
        return []

uni=pd.read_csv(os.path.join(OUT,'universe.csv'))
delisted_set = _load_delisted_or_halted_tickers()
if args.tickers:
    raw_tk = list(args.tickers)
else:
    raw_tk = list(uni.ticker)
    held_us = _load_active_us_holdings()
    seen_up = {str(x).upper() for x in raw_tk}
    added_held = [h for h in held_us if h not in seen_up]
    if added_held:
        raw_tk.extend(added_held)
        print(f'[持仓并入] 从 portfolio_state.json 自动并入 {len(added_held)} 只现役持仓: {", ".join(added_held)}', flush=True)
skipped_delisted = [t for t in raw_tk if str(t).upper() in delisted_set]
tk = [t for t in raw_tk if str(t).upper() not in delisted_set]
if skipped_delisted:
    print(f'[退市跳过] 跳过已登记退市/停牌股 ({len(skipped_delisted)}只): {", ".join(sorted(skipped_delisted))}', flush=True)
from datetime import datetime, timedelta
END=(datetime.now()+timedelta(days=1)).strftime('%Y-%m-%d')
failed=[]; done_n=0; t0=time.time(); rows_added=0; need_full=[]

def _clean(s):
    s=s.dropna(how='all').rename(columns={'Adj Close':'adj_close'})
    s.columns=[c.lower().replace(' ','_') for c in s.columns]
    s.index.name='date'
    # ⛔2026-09-16: 收盘后数小时内 yfinance 给的当日日线是半截的——open/high/low/volume 都有值, 只有
    #   close 与 adj_close 是 NaN。dropna(how='all') 删不掉它(它不是全空), 于是它被当作正常一行写入,
    #   还因为日期最大而成了"末日"; 增量下次只拉末日之后, 这行永远等不到重拉, NaN 就永久固化。
    #   实测后果: 09-14 全库 1392 只里 1291 只的 close 是空的。下游取价时它不报错也不叫,
    #   只是静默回退到上一个有值的交易日——research 的 NOW 近3月因此少算 9 个百分点。
    #   ⛔同族: 09-09 修过的 DXY 幽灵 bar(追加式写入 + 只认末日 = 坏行永久化)。见 feedback_fault_must_shout。
    if 'close' in s.columns:
        s=s[s['close'].notna()]
    return s

def pull(batch, tag, start, force_full=False):
    global done_n, rows_added
    yf_logger = logging.getLogger('yfinance')
    df = None
    for attempt in range(3):
        watcher = _Yf401LogWatch()
        yf_logger.addHandler(watcher)
        gen_before = _get_yf_reset_gen()
        try:
            # actions=True 才会带回 Dividends 与 Stock Splits 两列, 用来发现"这个窗口里发生过除权"
            df=yf.download(batch,start=start,end=END,auto_adjust=False,progress=False,threads=3,group_by='ticker',actions=True)
            if (df is None or df.empty) and watcher.saw_401 and attempt < 2:
                _reset_yf_session(expected_gen=gen_before)
                time.sleep(2*(attempt+1))
                continue
            break
        except Exception as e:
            if _is_yf_401(e) and attempt < 2:
                _reset_yf_session(expected_gen=gen_before)
            print(f'  [{tag}] 第{attempt+1}次失败 {type(e).__name__}: {str(e)[:80]}',flush=True); time.sleep(15*(attempt+1))
        finally:
            yf_logger.removeHandler(watcher)
    else:
        failed.extend(batch); return
    if df is None or df.empty:
        failed.extend(batch)
        if len(batch)>=10 and all(t in failed for t in batch):
            print(f'\n⛔⛔ [{tag}] 整批{len(batch)}只全部失败, 判为系统性故障, 熔断退出。',flush=True); sys.exit(3)
        return
    is_multi = isinstance(df.columns, pd.MultiIndex)
    lvl0 = set(df.columns.get_level_values(0)) if is_multi else set()
    for t in batch:
        try:
            # ⛔按列结构判不按batch长度判: 新版yfinance单ticker也返回MultiIndex, 09-09 --tickers AAPL 当场炸
            t_u = str(t).upper()
            if is_multi:
                col_key = t if t in lvl0 else (t_u if t_u in lvl0 else None)
                if col_key is None:
                    if args.incremental and not force_full and os.path.exists(os.path.join(PR,f'{t}.parquet')):
                        continue
                    failed.append(t); continue
                s_raw = df[col_key]
            elif len(batch) == 1:
                s_raw = df
            else:
                raise KeyError(t)
            s=_clean(s_raw)
            fp=os.path.join(PR,f'{t}.parquet')
            # ⛔2026-09-16: 一次分红或拆股会重算该标的**全部历史**行的 adj_close, 而增量只覆盖 lookback
            #   窗口内的行, 窗口以外的历史仍带着除权前的旧因子 —— 收盘价全对、日期全对、没有空值,
            #   只有复权因子是过期的, 断言查不出来(它查形状不查口径)。后果是跨越该除权日的长区间收益率系统性偏低。
            #   实证: 09-11 至 09-15 除权的 83 只全部中招, ADP 的 2025-09-15 adj_close 偏高 0.640%, VRSK 偏高 0.268%。
            #   所以窗口内一旦出现除权事件, 这只必须转全量重拉, 不能只补窗口。
            if args.incremental and not force_full and os.path.exists(fp):
                ev=[c for c in ('dividends','stock_splits') if c in s.columns]
                if ev and float(s[ev].fillna(0).abs().to_numpy().sum())>0:
                    need_full.append(t); continue
            s=s[[c for c in ('open','high','low','close','adj_close','volume') if c in s.columns]]
            if args.incremental and not force_full and os.path.exists(fp):
                old=pd.read_parquet(fp)
                if s.empty:
                    continue                                  # 无新数据, 不动旧文件
                s_tz = getattr(s.index, 'tz', None)
                o_tz = getattr(old.index, 'tz', None)
                s.index = pd.DatetimeIndex(s.index).tz_convert(o_tz) if s_tz is not None and o_tz is not None else s.index
                merged=pd.concat([old,s]); merged=merged[~merged.index.duplicated(keep='last')].sort_index()
                rows_added+=len(merged)-len(old); _atomic_to_parquet(merged, fp)
            else:
                if s.empty: failed.append(t); continue
                _atomic_to_parquet(s, fp)
            done_n+=1
        except Exception as e:
            failed.append(t); print(f'  ⛔ {t}: {type(e).__name__}: {str(e)[:120]}',flush=True)
    if len(batch)>=10 and all(t in failed for t in batch):
        print(f'\n⛔⛔ [{tag}] 整批{len(batch)}只全部失败, 判为系统性故障, 熔断退出。',flush=True); sys.exit(3)

def _repair_yahoo_null_close_batch(tickers_all):
    """兜底修复 Yahoo 1d 偶发 close=null(open/high/low/vol 在但 close 缺): 严格三校验后用 v8 meta.regularMarketPrice 回填。"""
    et = ZoneInfo('America/New_York')
    last_dates = {}
    for t in tickers_all:
        if str(t).upper() in delisted_set:
            continue
        fp = os.path.join(PR, f'{t}.parquet')
        if not os.path.exists(fp): continue
        o = pd.read_parquet(fp, columns=['close'])
        ov = o[o['close'].notna()]
        if len(ov):
            ts_max = pd.Timestamp(ov.index.max())
            if isinstance(ts_max, pd.Timestamp):
                ts_naive = ts_max.tz_localize(None) if ts_max.tzinfo is not None else ts_max
                last_dates[t] = pd.Timestamp(ts_naive.date())
    if not last_dates: return 0
    target_d = max(last_dates.values())
    if not isinstance(target_d, pd.Timestamp): return 0
    target_str = target_d.strftime('%Y-%m-%d')
    # 仅对落后 target_d 不超 7 天(排除长期退市/停牌)的标的尝试兜底
    cands = [t for t, d in last_dates.items() if (target_d - d).days in range(1, 8)]
    if not cands or len(cands) > len(last_dates) * 0.99:
        pass
    if not cands: return 0
    from crawler_http_client import CrawlerBlockedError, GuardedHttpSession
    blocked = False
    def _fix_one(sess, t):
        nonlocal blocked
        if blocked:
            return None
        url = f'https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=5d&interval=1d&events=div,splits'
        try:
            j = sess.get(url, expect_json=True, timeout=(5.0, 12.0)).json()['chart']['result'][0]
            m = j.get('meta', {})
            rmt_ts, rmp = m.get('regularMarketTime'), m.get('regularMarketPrice')
            if not rmt_ts or not rmp or float(rmp) <= 0: return None
            rmt = datetime.fromtimestamp(rmt_ts, tz=et)
            # 校验1: regularMarketTime 日期 == target_d 且已到收盘(>=15:59 ET)
            if rmt.strftime('%Y-%m-%d') != target_str or (rmt.hour, rmt.minute) < (15, 59): return None
            # 校验3: 当日无分红/拆股除权事件(保证 adj_close == close)
            ev = j.get('events') or {}
            for ek in ('dividends', 'splits'):
                for item in (ev.get(ek) or {}).values():
                    dts = item.get('date')
                    if dts and datetime.fromtimestamp(dts, tz=et).strftime('%Y-%m-%d') == target_str:
                        return None
            # 取当日 OHLCV(bar 缺则用 meta 兜底)
            q = (j.get('indicators', {}).get('quote') or [{}])[0]
            ts_list = j.get('timestamp') or []
            idx = next((i for i in range(len(ts_list)-1, -1, -1) if datetime.fromtimestamp(ts_list[i], tz=et).strftime('%Y-%m-%d') == target_str), None)
            o_arr, h_arr, l_arr, v_arr = q.get('open'), q.get('high'), q.get('low'), q.get('volume')
            o_v = (o_arr[idx] if idx is not None and isinstance(o_arr, list) else None) or float(rmp)
            h_v = (h_arr[idx] if idx is not None and isinstance(h_arr, list) else None) or m.get('regularMarketDayHigh') or float(rmp)
            l_v = (l_arr[idx] if idx is not None and isinstance(l_arr, list) else None) or m.get('regularMarketDayLow') or float(rmp)
            v_v = (v_arr[idx] if idx is not None and isinstance(v_arr, list) else None) or m.get('regularMarketVolume') or 0
            rmp = float(rmp)
            # 校验2: low <= regularMarketPrice <= high (0.2% 容差防微小数位漂移)
            if float(l_v) > 0 and float(h_v) > 0 and not (float(l_v) * 0.998 <= rmp <= float(h_v) * 1.002):
                return None
            return (t, float(o_v), float(h_v), float(l_v), rmp, rmp, float(v_v))
        except CrawlerBlockedError:
            blocked = True
            return None
        except Exception:
            return None
    repaired = 0
    with GuardedHttpSession('query1.finance.yahoo.com', timeout=(5.0, 12.0), max_retries=2, pool_maxsize=3) as sess:
        with ThreadPoolExecutor(max_workers=3) as ex:
            for res in ex.map(lambda tk_: _fix_one(sess, tk_), cands):
                if not res: continue
                t, o_v, h_v, l_v, c_v, ac_v, v_v = res
                fp = os.path.join(PR, f'{t}.parquet')
                old = pd.read_parquet(fp)
                old_tz = getattr(old.index, 'tz', None)
                ts_idx = pd.Timestamp(target_str, tz=old_tz) if old_tz is not None else pd.Timestamp(target_str)
                row = pd.DataFrame({'open':[o_v],'high':[h_v],'low':[l_v],'close':[c_v],'adj_close':[ac_v],'volume':[v_v]}, index=pd.DatetimeIndex([ts_idx], name='date'))
                merged = pd.concat([old, row]); merged = merged[~merged.index.duplicated(keep='last')].sort_index()
                _atomic_to_parquet(merged, fp); repaired += 1
    if repaired:
        print(f'  [v8_null_close_repair] target={target_str} 候选{len(cands)}只 成功三校验回填{repaired}只', flush=True)
    return repaired

if args.merge_only:
    pass
elif args.incremental:
    # 按每只末日分组, 同末日的一批拉
    groups={}
    for t in tk:
        fp=os.path.join(PR,f'{t}.parquet')
        last=None
        if os.path.exists(fp):
            o=pd.read_parquet(fp)
            # ⛔起点按"最后一个有效收盘日"算, 不按 index.max(): 后者会把半截bar当成已经走完的一天。
            ov=o[o['close'].notna()] if 'close' in o.columns else o
            last=ov.index.max() if len(ov) else None
        # ⛔从末日往回 lookback 天重拉, 不是只拉末日之后。追加式写入最怕数据源事后改口(拆股还原、
        #   幽灵bar撤回、半截bar补全), 只拉之后等于假定已写入的行永远正确。concat 后 keep='last' 覆盖旧值。
        start=(last-pd.Timedelta(days=args.lookback)).strftime('%Y-%m-%d') if last is not None else args.start
        groups.setdefault(start,[]).append(t)
    print(f'增量模式: {len(tk)}只, 起点分组 {sorted(groups)[:5]}{"..." if len(groups)>5 else ""}',flush=True)
    for start,ts in sorted(groups.items()):
        for i in range(0,len(ts),args.batch):
            pull(ts[i:i+args.batch],f'{start}起 批{i//args.batch+1}',start)
    n_exdiv=0
    if need_full:
        # 除权标的转全量: 只有重拉 1990 至今, 整条 adj_close 才会用上新因子
        todo=list(need_full); need_full.clear(); n_exdiv=len(todo)
        print(f'\n⛔ {n_exdiv} 只在窗口内除权, 转全量重拉(除权会重算全部历史 adj_close): {todo[:12]}{"..." if n_exdiv>12 else ""}',flush=True)
        ex_bs = min(args.batch, 25)
        for i in range(0,len(todo),ex_bs):
            pull(todo[i:i+ex_bs],f'除权全量 批{i//ex_bs+1}','1990-01-01',force_full=True)
            time.sleep(1.5)
        # 除权全量失败的单票立刻逐只重试一次(消除 launchd/Yahoo 瞬时限流导致漏票)
        ex_retry = [t for t in todo if t in failed]
        if ex_retry:
            failed = [t for t in failed if t not in ex_retry]
            for t in ex_retry:
                time.sleep(1.0)
                pull([t], f'除权重拉{t}', '1990-01-01', force_full=True)
        # ⛔转全量的那批若失败, 这些股本轮既没走增量(被 continue 跳过)也没落全量, 当天数据会静默缺失。
        #   所以必须在这里点名, 让它出现在输出里而不是消失。
        lost=[t for t in todo if t in failed]
        if lost:
            print(f'⛔⛔ 其中 {len(lost)} 只全量重拉失败, 本轮既未增量也未全量, 数据停在昨天: {lost}',flush=True)
    rows_added += _repair_yahoo_null_close_batch(tk)
    print(f'DONE 增量: 处理{done_n}只 新增{rows_added}行 除权转全量{n_exdiv}只 失败{len(failed)} 用时{(time.time()-t0)/60:.1f}分',flush=True)
else:
    print(f'全量模式: {len(tk)}只 {args.start}至{END}',flush=True)
    for i in range(0,len(tk),args.batch):
        b=tk[i:i+args.batch]; pull(b,f'批{i//args.batch+1}/{(len(tk)+args.batch-1)//args.batch}',args.start)
        print(f'批{i//args.batch+1} 完成 | 写入{done_n} | 失败{len(failed)} | {(time.time()-t0)/60:.1f}分',flush=True); time.sleep(2)
    if failed:
        retry=list(failed); failed=[]
        for t in retry: pull([t],f'重拉{t}',args.start); time.sleep(1)
    print(f'DONE 全量: {done_n}/{len(tk)} 失败{len(failed)} 用时{(time.time()-t0)/60:.1f}分',flush=True)

if not args.merge_only:
    # 更新 manifest 的拉取时间与失败清单(其他字段保留)
    mp=os.path.join(OUT,'manifest.json')
    try:
        with open(mp, 'r', encoding='utf-8') as f:
            m=json.load(f)
    except Exception:
        m={}
    m.update(dict(start=args.start if not args.incremental else m.get('start'),last_pull=time.strftime('%Y-%m-%dT%H:%M:%S%z'),last_mode='incremental' if args.incremental else 'full',
                  last_failed=failed,last_rows_added=rows_added if args.incremental else None))
    _atomic_dump_json(m, mp, indent=1)
if args.merge or args.merge_only:
    import polars as pl
    from us_schema_guards import validate_all_daily_slice
    merge_target = args.merge_out or os.path.join(OUT, 'all_daily.parquet')
    tmp_merge = merge_target + '.tmp'
    lf_merge = (
        pl.scan_parquet(
            os.path.join(PR, '*.parquet'),
            include_file_paths='fp',
            extra_columns='ignore',
            missing_columns='insert',
            cast_options=pl.ScanCastOptions(integer_cast='allow-float', datetime_cast='nanosecond-downcast'),
        )
        .with_columns(
            pl.col('fp').str.extract(r'([^/]+)\.parquet$', 1).alias('ticker'),
            pl.col('date').dt.replace_time_zone(None).dt.cast_time_unit('ns'),
        )
        .select(['date', 'ticker', 'open', 'high', 'low', 'close', 'adj_close', 'volume'])
        .sort(['ticker', 'date'])
    )
    try:
        lf_merge.sink_parquet(tmp_merge)
        os.replace(tmp_merge, merge_target)
    except Exception:
        if os.path.exists(tmp_merge):
            os.remove(tmp_merge)
        raise

    lf_out = pl.scan_parquet(merge_target)
    stats = lf_out.select([
        pl.len().alias('n_rows'),
        pl.col('ticker').n_unique().alias('n_tk'),
        pl.col('date').max().alias('last_d'),
    ]).collect()
    n_rows = int(stats['n_rows'][0])
    n_tk = int(stats['n_tk'][0])
    last_d = pd.Timestamp(stats['last_d'][0])
    assert isinstance(last_d, pd.Timestamp)
    cut_30d = last_d.to_pydatetime() - timedelta(days=30)
    recent_30d = lf_out.filter(pl.col('date') >= cut_30d).collect()
    recent_30d = validate_all_daily_slice(recent_30d, full=True)
    delisted_up = list(delisted_set)
    active_all_n = int(
        lf_out.filter(~pl.col('ticker').str.to_uppercase().is_in(delisted_up)).select(pl.col('ticker').n_unique()).collect().item()
    ) if delisted_up else n_tk
    active_n = active_all_n if active_all_n > 0 else n_tk
    active_30d = recent_30d.filter(~pl.col('ticker').str.to_uppercase().is_in(delisted_up)) if delisted_up else recent_30d
    if active_30d.height == 0:
        active_30d = recent_30d
    cov = int(
        active_30d.filter((pl.col('date') == last_d.to_pydatetime()) & pl.col('close').is_not_null() & pl.col('close').is_not_nan())
        .select(pl.col('ticker').n_unique()).item()
    )
    nan_recent = int(recent_30d.filter(pl.col('close').is_null() | pl.col('close').is_nan()).height)
    print(f'合并 all_daily.parquet: {n_rows:,}行 {n_tk}只(活跃{active_n}只) 末日{last_d.date()} 覆盖{cov}/{active_n}({cov/active_n:.1%}) 近30日空收盘{nan_recent}行',flush=True)
    day_cnts = (
        active_30d.filter(pl.col('close').is_not_null() & pl.col('close').is_not_nan())
        .group_by('date').agg(pl.col('ticker').n_unique().alias('n'))
        .sort('date')
        .iter_rows()
    )
    c = list(day_cnts)
    drop = None
    if len(c) >= 2:
        for (d0, c0), (d1, c1) in zip(c, c[1:]):
            if c0 > 0 and c1 / c0 < 0.80:
                drop = (str(pd.Timestamp(d0).date()), c0, str(pd.Timestamp(d1).date()), c1, c1 / c0 - 1)
    if drop:
        print(f'⛔⛔ 相邻交易日覆盖跳水: {drop[0]} {drop[1]}只 -> {drop[2]} {drop[3]}只 ({drop[4]*100:+.1f}%), 退出码 4',flush=True); sys.exit(4)
    if cov < active_n*0.90 or nan_recent:
        print(f'⛔⛔ 末日覆盖不足 90% 或近30日仍有空收盘行 — 库不可用于回测, 退出码 4',flush=True); sys.exit(4)
elif args.merge_only:
    pass
elif args.incremental:
    print('⛔ 提醒: 逐只文件已更新, all_daily.parquet 未合并, 加 --merge 或手动合并',flush=True)
sys.exit(0 if not failed else 1)
