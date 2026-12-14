#!/opt/homebrew/bin/python3
"""开盘啦 异动提醒数据每日存档(2026-10-19 建, Buwen: "有办法长期弄他的数据接口吧")
接口是开盘啦 App 自用的, 未公开, 随时可能改版或加签名; 所以每天落一份本地档, 接口哪天断了历史也不丢。

存什么(data/kpl/):
  severe_his.json      严重异动历史, 增量合并(键=代码+异动日期+触发条件), 永不删旧行
  pianlizhi/YYYYMMDD_HHMM.json   今日"涨到涨停就会触发严重异动"的临界名单, 盘中多次快照
  zdjk/YYYYMMDD.json   重点监控当日名单
用法: python3 scripts/kpl_archive.py [his|pianlizhi|all]   (launchd: 09:45/14:40 跑 pianlizhi, 15:25 跑 all)
⛔ 接口返回空或 errcode 不是 0, 一律飞书报警并非零退出, 不当成"今天没有异动"。"""
import fcntl, json, os, sys, time, gzip, zlib, datetime, subprocess, urllib.request

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from cn_trading_calendar import is_cn_trading_day
from crawler_guard_lib import atomic_write_json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'kpl')
BASE = {'PhoneOSNew': 2, 'UserID': 0, 'VerSion': '6.2.30.2', 'apiv': 'w47'}   # App 升级后若接口失效, 先改这里的版本号


def alert(msg):
    print(msg, flush=True)
    try:
        subprocess.run(['bash', os.path.expanduser('~/.claude/session-remote/fs-reply.sh'), f'[astock⛔] {msg}'],
                       capture_output=True, timeout=20)
    except Exception:
        pass


def get(host, params):
    q = '&'.join(f'{k}={v}' for k, v in {**BASE, **params}.items())
    req = urllib.request.Request(f'https://{host}.kaipanla.com/w1/api/index.php?{q}', headers={'User-Agent': 'kpl/6.2.30.2'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    raw = None
    last_err = None
    for wait in (0, 2, 5):
        if wait: time.sleep(wait)
        try:
            raw = opener.open(req, timeout=20).read()
            break
        except Exception as e:
            last_err = e
    if raw is None:
        raise last_err
    for f in (gzip.decompress, zlib.decompress, lambda b: zlib.decompress(b, -15), lambda b: b):
        try:
            txt = f(raw).decode('utf-8')
            break
        except Exception:
            txt = ''
    if not txt.strip():
        raise RuntimeError(f'{params.get("a")} 返回空')
    d = json.loads(txt)
    if str(d.get('errcode', '0')) != '0':
        raise RuntimeError(f'{params.get("a")} errcode={d.get("errcode")} {d.get("errmsg", "")}')
    return d


def his():
    p = os.path.join(OUT, 'severe_his.json')
    lock_p = os.path.join(ROOT, 'data', '.locks', 'kpl_severe_his.lock')
    os.makedirs(os.path.dirname(lock_p), exist_ok=True)
    with open(lock_p, 'a+', encoding='utf-8') as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if os.path.exists(p):
                with open(p, 'r', encoding='utf-8') as f:
                    old = json.load(f)
            else:
                old = {'rows': []}
            key = lambda r: (r[0], r[18], r[2])
            seen = {key(r) for r in old['rows']}
            new, idx, total = [], 0, None
            while True:
                d = get('apphis', {'c': 'StockBidYiDong', 'a': 'GetYDTPZFPL_W46_HisAll', 'Index': idx})
                L = d.get('List_His') or []
                total = d.get('List_His_Total')
                fresh = [r for r in L if key(r) not in seen]
                new += fresh
                idx += len(L)
                # 首次全量; 之后翻到整页都是旧记录就停
                if not L or (old['rows'] and not fresh) or (total and idx >= int(total)):
                    break
                time.sleep(0.6)
            rows = new + old['rows']
            rows.sort(key=lambda r: r[18], reverse=True)
            atomic_write_json(p, {'total_api': total, 'updated': datetime.datetime.now().isoformat(timespec='seconds'), 'rows': rows}, indent=None)
            print(f'严重异动历史: 新增 {len(new)} 条, 本地共 {len(rows)} 条, 接口总数 {total}')
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def pianlizhi():
    d = get('apphwhq', {'c': 'StockBidYiDong', 'a': 'GetPianLiZhi_W46'})
    os.makedirs(os.path.join(OUT, 'pianlizhi'), exist_ok=True)
    fn = datetime.datetime.now().strftime('%Y%m%d_%H%M') + '.json'
    atomic_write_json(os.path.join(OUT, 'pianlizhi', fn), d, indent=None)
    print(f'临界名单 {fn}: 今日 {len(d.get("List_Today") or [])} 只, 明日 {len(d.get("List_Tormorow") or [])} 只')


def zdjk():
    d = get('apphwhq', {'c': 'StockBidYiDong', 'a': 'GetYDTP_ZDJK_Today'})
    os.makedirs(os.path.join(OUT, 'zdjk'), exist_ok=True)
    atomic_write_json(os.path.join(OUT, 'zdjk', datetime.date.today().strftime('%Y%m%d') + '.json'), d, indent=None)
    print(f'重点监控 {len(d.get("List") or [])} 只')


def main():
    if not is_cn_trading_day(datetime.date.today()):
        print('非交易日跳过'); return 0
    os.makedirs(OUT, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    jobs = {'his': [his], 'pianlizhi': [pianlizhi], 'zdjk': [zdjk], 'all': [his, pianlizhi, zdjk]}[what]
    bad = []
    for j in jobs:
        try:
            j()
        except Exception as e:
            bad.append(f'{j.__name__}: {type(e).__name__} {e}')
    if bad:
        alert('开盘啦存档失败(接口可能改版, 先查 BASE 里的版本号): ' + ' | '.join(bad))
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
