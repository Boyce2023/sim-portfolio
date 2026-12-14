#!/opt/homebrew/bin/python3.13
"""A股日线库每日追加 (data/cn_hk_price_db/a_daily.parquet)。

2026-09-22 建。起因: 该库 09-09 一次性建库到 09-08, 建库脚本放在 /tmp 已被清掉, 此后**从来没有每日追加的脚本**。
memory 记的"增量走 kline_cache.update_from_db"是反的, 那个函数只从本库读、不往本库写。
09-09 到 09-15 库里残留每天约 1792 行(九成是深市 002/000 段, adj_close 与 qfq_factor 全空), 是某次半截补数留下的。

做法:
  1. 找到最后一个"完整"交易日(当日行数 >= 基准日行数的 97%), 丢弃其后所有残行。
  2. 用 iFinD history 批量拉(60只一批)之后每个交易日的 OHLC/成交量/成交额/换手率/前收盘。
     单位已于 2026-09-22 对 688758/600519/000001 在 09-08 逐字段核对: volume=股, amount=元, turnoverRatio=百分数(除以100入库)。
  3. 除权识别: 前收盘 / 库内上一收盘 偏离超过 0.1% 视为除权除息, 该股此前全部行 qfq_factor /= r
     (A股 前复权 adj_close = close / qfq_factor, 最新因子为 1)。
  4. oshare 沿用该股库内最后一个值。
  5. 校验: 每个新日期行数 >= 基准 97%, close 无空值; 抽样与腾讯日K比对收盘价。
  6. 写临时文件, 校验通过再原子替换, 原文件备份为 a_daily.parquet.bak。

用法:
  DRY_RUN=1 python3.13 scripts/cn_price_db_update.py        # 只拉数与校验, 不写库
  python3.13 scripts/cn_price_db_update.py                  # 真写
  END=2026-09-21 python3.13 scripts/cn_price_db_update.py   # 指定截止日
⛔ 15:30 之前运行时截止日自动取前一日, 不写当天未收盘的 bar。
"""
import os, sys, json, time, datetime as dt, urllib.request
os.environ.setdefault("NO_PROXY", "*")
os.environ.setdefault("no_proxy", "*")
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from cn_trading_calendar import cn_trading_days_between
try:
    import ifind_data_layer as I
except ImportError:
    I = None

DB = os.path.join(ROOT, "data", "cn_hk_price_db", "a_daily.parquet")
DRY = os.environ.get("DRY_RUN") == "1"
COMPLETE_RATIO = 0.97
EXRIGHT_TOL = 0.001
BATCH = 60


def fs_alert(msg):
    """⛔2026-09-29: 09-24 起 iFinD 令牌过期, 本脚本每天 15:40 崩在 URLError, 只在 /tmp 日志留了回溯,
    价格库停在 09-23 四天没人知道(main 数据资产盘点才发现)。失败与降级都必须发到飞书, 首行带 ⛔ 才过白名单。"""
    if DRY:
        print(f"   [DRY_RUN 不发飞书] {msg}", flush=True); return
    try:
        import subprocess
        subprocess.run(["bash", os.path.expanduser("~/.claude/session-remote/fs-reply.sh"), msg],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, timeout=30)
    except Exception as e:
        print(f"   飞书发送异常 {e}", flush=True)


def die(msg, code=1):
    print(f"⛔ {msg}", flush=True)
    fs_alert(f"⛔[A股价格库] cn_price_db_update 失败, 未写库: {msg}")
    sys.exit(code)


def target_end():
    if os.environ.get("END"):
        return os.environ["END"]
    now = dt.datetime.now()
    d = now.date()
    if now.hour * 100 + now.minute < 1530:
        d = d - dt.timedelta(days=1)
    return d.isoformat()


def fetch_ifind(tickers, start, end):
    if I is None:
        raise RuntimeError("ifind_data_layer unavailable")
    rows, failed = [], []
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i:i + BATCH]
        for attempt in range(3):
            r = I.history(",".join(batch), start, end,
                          "open,high,low,close,volume,amount,turnoverRatio,preClose")
            if r.get("errorcode") in (0, "0"):
                break
            time.sleep(2 + attempt * 3)
        else:
            print(f"   批次 {i//BATCH} 三次失败 errorcode={r.get('errorcode')} {r.get('errmsg','')[:60]}", flush=True)
            failed += batch
            continue
        got = set()
        for t in r.get("tables") or []:
            code = t.get("thscode"); tm = t.get("time") or []; tb = t.get("table") or {}
            got.add(code)
            for j, d in enumerate(tm):
                g = lambda k: (tb.get(k) or [None] * len(tm))[j]
                if g("close") is None:
                    continue  # 停牌
                rows.append({"date": d, "ticker": code, "open": g("open"), "high": g("high"),
                             "low": g("low"), "close": g("close"), "volume": g("volume"),
                             "amount": g("amount"), "turn_pct": g("turnoverRatio"), "preclose": g("preClose")})
        failed += [c for c in batch if c not in got]
        if (i // BATCH) % 10 == 0:
            print(f"   已拉 {min(i+BATCH, len(tickers))}/{len(tickers)}", flush=True)
    return pd.DataFrame(rows), failed


_PROG = {"n": 0, "on": False}   # fetch_baostock 每拉完一只 n+1, 看门狗据此判"拉数中途不动了"


def _patch_baostock_recv(passthrough=()):
    """2026-10-20: baostock 原版 send_msg 在服务器关掉连接后 recv() 一直返回空字节, while True 空转 100% CPU 永不退出,
    它的 except Exception 还会吞掉我们 SIGALRM 抛的超时异常。10-19 15:40 那次拉到 5000 只后卡在这里 12 小时
    (连接 CLOSE_WAIT, 电脑夜里睡眠, 按醒着时间计的 2.5 小时看门狗没到点)。
    换成: 收到空字节=连接已断, 按原版出错口径返回 None(调用方走重新登录); socket 20 秒超时; passthrough 里的异常原样抛出。"""
    import baostock.util.socketutil as S
    cons, context = S.cons, S.context

    def send_msg(msg):
        try:
            s = getattr(context, "default_socket", None)
            if s is None:
                return None
            s.settimeout(20)
            s.send(bytes(msg + "\n", encoding="utf-8"))
            receive = b""
            while receive[-13:] != b"<![CDATA[]]>\n":
                r = s.recv(8192)
                if not r:
                    raise ConnectionError("服务器已关闭连接")
                receive += r
            head_str = bytes.decode(receive[0:cons.MESSAGE_HEADER_LENGTH])
            head_arr = head_str.split(cons.MESSAGE_SPLIT)
            if head_arr[1] in cons.COMPRESSED_MESSAGE_TYPE_TUPLE:
                n = int(head_arr[2])
                body = receive[cons.MESSAGE_HEADER_LENGTH:cons.MESSAGE_HEADER_LENGTH + n]
                return head_str + bytes.decode(S.zlib.decompress(body))
            return bytes.decode(receive)
        except passthrough:
            raise
        except Exception as ex:
            print(f"   baostock 收数异常 {type(ex).__name__}: {ex}", flush=True)
            return None
    S.send_msg = send_msg


def _wd_loop(on_fire, sleep=time.sleep, now=time.time, total=9000, stall=900):
    """整体看门狗。只计电脑醒着的时间: 两次检查间隔超过 5 分钟视为睡眠, 不计入。
    两条线哪条先到就报警退出: ①醒着累计 total 秒(正常全市场约 55 分钟) ②拉数期间醒着 stall 秒一只都没拉完。
    2026-10-20 加②: 10-19 那次卡死前已醒着跑了约 1.6 小时, 只靠①要再等近 1 小时, 而②会在卡住 15 分钟时就叫。"""
    awake, quiet, seen, last = 0.0, 0.0, _PROG["n"], now()
    while True:
        sleep(30)
        t = now(); gap = t - last; last = t
        if gap < 300:
            awake += gap
            quiet = quiet + gap if (_PROG["on"] and _PROG["n"] == seen) else 0.0
        seen = _PROG["n"]
        if awake >= total:
            return on_fire(f"运行超过 {total/3600:.1f} 小时")
        if quiet >= stall:
            return on_fire(f"拉数停在第 {seen} 只已 {quiet/60:.0f} 分钟")


def _probe_tencent_live_date():
    """快速探测腾讯指数最新交易日（<0.2s），判断是否可用批量快照秒拉当日全市场日线。"""
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        raw = op.open(urllib.request.Request("http://qt.gtimg.cn/q=sh000001", headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"}), timeout=5).read().decode("gbk", "ignore")
        p = raw.split('="', 1)[1].split("~")
        ts = str(p[30])[:8]
        return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if len(ts) == 8 and ts.isdigit() else None
    except Exception:
        return None


def fetch_tencent_batch(tickers, expected_date):
    """腾讯实时批量快照并发拉取当日全市场收盘日线（80只/批 × 16线程，5203只约3至8秒）。
    单位已于 2026-11-23 实测核验（600519/000001/688758/300750/601318）：
    - p[3]=close, p[4]=preclose(交易所除权后前收), p[5]=open, p[33]=high, p[34]=low, p[37]=成交额(万元), p[38]=换手率(%)
    - p[36]=成交量：科创板 688/689 为股，其余主板/创业板为手(*100转股)，并叠加 vwap 物理自校验零量纲误差。
    """
    from concurrent.futures import ThreadPoolExecutor
    exp_nodash = expected_date.replace("-", "")
    chunks = [tickers[i:i + 80] for i in range(0, len(tickers), 80)]

    def _pull(ch):
        ql = [f"{tk.split('.')[1].lower()}{tk.split('.')[0]}" for tk in ch]
        tk_by_code = {tk.split(".")[0]: tk for tk in ch}
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        raw = ""
        for att in range(3):
            try:
                raw = op.open(urllib.request.Request("http://qt.gtimg.cn/q=" + ",".join(ql), headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"}), timeout=6).read().decode("gbk", "ignore")
                if raw:
                    break
            except Exception:
                time.sleep(0.5 * (att + 1))
        out, got = [], set()
        for ln in raw.splitlines():
            if "~" not in ln:
                continue
            p = ln.split("~")
            if len(p) < 39:
                continue
            code = p[2].strip()
            tk = tk_by_code.get(code)
            if not tk:
                continue
            got.add(tk)
            dt_s = str(p[30])[:8]
            if dt_s != exp_nodash:
                continue  # 停牌或非当日
            try:
                cl, pc, op_v, hi, lo = float(p[3]), float(p[4]), float(p[5]), float(p[33]), float(p[34])
                vol_raw = float(p[36]) if p[36] else 0.0
                amt = float(p[37]) * 10000.0 if p[37] else 0.0
                turn_pct = float(p[38]) if p[38] else 0.0
            except Exception:
                continue
            if cl <= 0 or op_v <= 0 or vol_raw <= 0:
                continue  # 停牌/无成交
            vol_sh = vol_raw if code.startswith(("688", "689")) else vol_raw * 100.0
            # 物理量纲自校验：vwap 必须落在 [low*0.5, high*2.0] 内
            if amt > 0 and vol_sh > 0 and lo > 0 and hi > 0:
                vwap = amt / vol_sh
                if vwap < lo * 0.5 and abs((amt / vol_raw) - cl) < cl * 0.5:
                    vol_sh = vol_raw
                elif vwap > hi * 2.0 and abs((amt / (vol_raw * 100.0)) - cl) < cl * 0.5:
                    vol_sh = vol_raw * 100.0
            out.append({
                "date": expected_date, "ticker": tk, "open": op_v, "high": hi, "low": lo,
                "close": cl, "preclose": pc, "volume": vol_sh, "amount": amt, "turn_pct": turn_pct,
            })
        miss = [t for t in ch if t not in got]
        return out, miss

    rows, failed = [], []
    with ThreadPoolExecutor(max_workers=4) as ex:  # capped <=4 per qt.gtimg.cn policy
        for out_c, miss_c in ex.map(_pull, chunks):
            rows.extend(out_c)
            failed.extend(miss_c)
    return pd.DataFrame(rows), failed


def _fetch_tencent_kline_gap(tickers, start, end):
    """用腾讯日K接口并发补拉极少数复牌股缺口（1至15只约0.5秒），免除日常阻塞 baostock。"""
    from concurrent.futures import ThreadPoolExecutor
    def _one(tk):
        code, ex = tk.split(".")
        url = f"https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={ex.lower()}{code},day,{start},{end},160,"
        try:
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            j = json.loads(op.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"}), timeout=6).read())
            kl = j.get("data", {}).get(f"{ex.lower()}{code}", {}).get("day") or []
            out = []
            prev_c = None
            for bar in kl:
                if len(bar) < 6:
                    continue
                d_s, o_v, c_v, h_v, l_v, vol_h = bar[0], float(bar[1]), float(bar[2]), float(bar[3]), float(bar[4]), float(bar[5])
                vol_sh = vol_h if code.startswith(("688", "689")) else vol_h * 100.0
                out.append({
                    "date": d_s, "ticker": tk, "open": o_v, "high": h_v, "low": l_v, "close": c_v,
                    "preclose": prev_c if prev_c is not None else np.nan,
                    "volume": vol_sh, "amount": vol_sh * c_v, "turn_pct": 0.0,
                })
                prev_c = c_v
            return out
        except Exception:
            return []
    rows = []
    with ThreadPoolExecutor(max_workers=3) as ex:  # capped <=3 per web.ifzq.gtimg.cn policy (HTTP 501 at >3)
        for r in ex.map(_one, tickers):
            rows.extend(r)
    return pd.DataFrame(rows)


def _verify_exrights_cross_source(ev_df, new_df):
    """用新浪实时快照独立交叉核验腾讯识别出的除权前收盘（0.1秒级，双独立源防误判）。"""
    if ev_df.empty or len(ev_df) > 50:
        return ev_df
    try:
        tks = sorted(ev_df["ticker"].unique().tolist())
        ql = [f"{tk.split('.')[1].lower()}{tk.split('.')[0]}" for tk in tks]
        tk_by_q = {f"{tk.split('.')[1].lower()}{tk.split('.')[0]}": tk for tk in tks}
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            "http://hq.sinajs.cn/list=" + ",".join(ql),
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36", "Referer": "https://finance.sina.com.cn"},
        )
        raw = op.open(req, timeout=5).read().decode("gbk", "ignore")
        sina_pc = {}
        for ln in raw.splitlines():
            if '="' not in ln:
                continue
            head, body = ln.split('="', 1)
            qsym = head.rsplit("_", 1)[-1].strip()
            tk = tk_by_q.get(qsym)
            parts = body.split(",")
            if tk and len(parts) > 3 and parts[2]:
                sina_pc[tk] = float(parts[2])
        agreed = 0
        for idx, row in ev_df.iterrows():
            spc = sina_pc.get(row["ticker"])
            if spc and spc > 0:
                m = (new_df["ticker"] == row["ticker"]) & (new_df["date"] == row["date"])
                prev_c = float(new_df.loc[m, "prev_close"].iloc[0])
                if prev_c > 0:
                    r_sina = spc / prev_c
                    if abs(r_sina - float(row["r"])) < 0.002:
                        agreed += 1
                    else:
                        ev_df.loc[idx, "r"] = r_sina
        ev_df = ev_df[(ev_df["r"] - 1).abs() > EXRIGHT_TOL]
        print(f"   新浪双源除权复核完成: 确认 {len(ev_df)} 起 (双源一致 {agreed}/{len(tks)})", flush=True)
    except Exception as e:
        print(f"   [WARN] 新浪除权复核跳过({e})，沿用交易所前收", flush=True)
    return ev_df


def fetch_baostock(tickers, start, end, die_on_login_fail=True):
    """iFinD 不可用时的备用源(2026-09-29 加)。baostock 单进程(并行 login 会被拉黑), 约 0.3 秒一只。
    字段与 iFinD 同单位: volume=股, amount=元, turn=百分数, preclose=交易所前收盘(除权后), 除权识别照常。
    ⛔免费源收盘后结算慢, 当天的 bar 可能还没有, 由 main() 的末尾裁剪处理, 不在这里补猜。"""
    import baostock as bs, signal
    class _TO(Exception): pass
    def _alarm(sig, frm): raise _TO()
    signal.signal(signal.SIGALRM, _alarm)
    _patch_baostock_recv((_TO,))
    _PROG["on"] = True
    # 2026-10-13: login/logout 原来不在超时保护内, 10-13 16:35 一次手动补跑卡在 login 里 100% CPU 空转近 4 小时
    def _guard(fn, sec=30):
        try:
            signal.alarm(sec); r = fn(); signal.alarm(0); return r
        except Exception:
            signal.alarm(0); return None
    for _ in range(3):
        lg = _guard(bs.login)
        if lg is not None and lg.error_code == "0":
            break
        time.sleep(2)
    else:
        _PROG["on"] = False
        if die_on_login_fail:
            die("baostock 登录 3 次失败或超时")
        return pd.DataFrame(), list(tickers)
    rows, failed = [], []
    for i, tk in enumerate(tickers):
        code, ex = tk.split(".")
        got = False
        for attempt in range(2):
            try:
                signal.alarm(15)
                rs = bs.query_history_k_data_plus(f"{ex.lower()}.{code}",
                        "date,open,high,low,close,preclose,volume,amount,turn,tradestatus",
                        start_date=start, end_date=end, frequency="d", adjustflag="3")
                if rs.error_code != "0":
                    # 2026-10-17: 10-16 15:40 那次拉到约 3300 只时连接断了("接收数据异常"/Broken pipe), 原来只等 1 秒原样重试,
                    #   会话已死, 之后 1284 只全失败。改为先重新登录再重试。
                    signal.alarm(0); _guard(bs.logout); _guard(bs.login); time.sleep(1); continue
                while rs.next():
                    d = rs.get_row_data()
                    if d[9] != "1" or not d[4]:
                        continue  # 停牌
                    f = lambda x: float(x) if x not in ("", None) else None
                    rows.append({"date": d[0], "ticker": tk, "open": f(d[1]), "high": f(d[2]), "low": f(d[3]),
                                 "close": f(d[4]), "preclose": f(d[5]), "volume": f(d[6]), "amount": f(d[7]),
                                 "turn_pct": f(d[8])})
                signal.alarm(0); got = True; break
            except _TO:
                signal.alarm(0)
                _guard(bs.logout); _guard(bs.login)
        if not got:
            failed.append(tk)
        _PROG["n"] += 1
        if (i + 1) % 500 == 0:
            print(f"   baostock 已拉 {i+1}/{len(tickers)} 失败 {len(failed)}", flush=True)
    _guard(bs.logout)
    _PROG["on"] = False
    return pd.DataFrame(rows), failed


def trade_days(start, end):
    """区间内的 A 股交易日(baostock 交易日历)。用来区分"真的没有交易日"与"有交易日但源还没结算"。
    ⛔取不到日历时返回 None, 调用方按"不确定"处理, 不许当成没有交易日。"""
    try:
        import baostock as bs
        _patch_baostock_recv()
        bs.login()
        rs = bs.query_trade_dates(start_date=start, end_date=end)
        out = []
        while rs.next():
            d, flag = rs.get_row_data()[:2]
            if flag == "1":
                out.append(d)
        bs.logout()
        return out if rs.error_code == "0" else None
    except Exception:
        return None


def sina_close(ticker, d):
    """腾讯日K被限流时(2026-09-29 实测 HTTP 501)的第二锚点。"""
    code, ex = ticker.split(".")
    try:
        import requests
        s = requests.Session(); s.trust_env = False
        r = s.get("https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData",
                  params=dict(symbol=f"{ex.lower()}{code}", scale=240, ma="no", datalen=10), timeout=10)
        for x in r.json() or []:
            if x.get("day") == d:
                return float(x["close"])
    except Exception:
        pass
    return None


def tencent_close(ticker, d):
    code, ex = ticker.split(".")
    url = f"https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={ex.lower()}{code},day,{d},{d},1,"
    try:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"},
        )
        j = json.loads(op.open(req, timeout=10).read())
        k = j["data"][f"{ex.lower()}{code}"].get("day") or []
        return float(k[0][2]) if k else None
    except Exception:
        return None



def backfill_stale(df, last_ok, end):
    """2026-10-12: 股票池原取"最后完整日在库者", 某只股票恰在那天停牌就永久掉出池子(实证: 新华传媒 09-04 停牌,
    09-21 复牌连拉 10 板, 库里一直停在 09-04; 园林股份等共 28 只)。近 120 天出现过、最后日期早于 last_ok 的股票,
    按各自缺口补拉到 min(end, last_ok), 逐只做除权识别后并回。返回 (新df, 补回行数)。"""
    recent = df[df["date"] >= last_ok - pd.Timedelta(days=120)]
    lastd = recent.groupby("ticker")["date"].max()
    stale = lastd[lastd < last_ok]
    if not len(stale) or os.environ.get("UNIVERSE_LIMIT"):
        return df, 0
    cap = min(pd.Timestamp(end), last_ok).date().isoformat()
    # 先用腾讯批量快照 <0.3s 筛查候选停牌股是否已复牌（免除每日无谓登录 baostock）
    live_dt = _probe_tencent_live_date()
    check_list = list(stale.index)
    if live_dt:
        chk_df, _ = fetch_tencent_batch(check_list, live_dt)
        resumed = sorted(chk_df["ticker"].unique().tolist()) if len(chk_df) else []
        if not resumed:
            print(f"   停牌后复牌补拉: {len(stale)} 只候选, 腾讯快筛均未复牌(跳过 baostock)", flush=True)
            return df, 0
        check_list = resumed
    gap_start = (stale.loc[check_list].min() + pd.Timedelta(days=1)).date().isoformat()
    bs_list = [tk for tk in check_list if tk.endswith((".SH", ".SZ"))]
    got_parts = []
    got_bs = pd.DataFrame()
    if bs_list:
        try:
            got_bs, _ = fetch_baostock(bs_list, gap_start, cap, die_on_login_fail=False)
        except Exception as e:
            print(f"   [WARN] backfill_stale baostock 异常({e}), 降级腾讯日K", flush=True)
            got_bs = pd.DataFrame()
    if not got_bs.empty:
        got_bs = got_bs[pd.to_datetime(got_bs["date"]) > got_bs["ticker"].map(stale)]
        if not got_bs.empty:
            got_parts.append(got_bs)
    covered = set(got_bs["ticker"].unique()) if not got_bs.empty else set()
    tc_list = [tk for tk in check_list if tk not in covered]
    if tc_list:
        got_tc = _fetch_tencent_kline_gap(tc_list, gap_start, cap)
        if not got_tc.empty:
            got_tc = got_tc[pd.to_datetime(got_tc["date"]) > got_tc["ticker"].map(stale)]
            if not got_tc.empty:
                got_parts.append(got_tc)
    if not got_parts:
        print(f"   停牌后复牌补拉: {len(stale)} 只候选, 均无新行(仍停牌或已退市)", flush=True)
        return df, 0
    sa = pd.concat(got_parts, ignore_index=True); sa["date"] = pd.to_datetime(sa["date"])
    for c in ["open", "high", "low", "close", "volume", "amount", "turn_pct", "preclose"]:
        sa[c] = pd.to_numeric(sa[c], errors="coerce")
    sa = sa.dropna(subset=["close"]).drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"])
    last_close = df.sort_values("date").groupby("ticker")["close"].last()
    last_oshare = df.sort_values("date").groupby("ticker")["oshare"].last()
    sa["prev_close"] = sa.groupby("ticker")["close"].shift(1).fillna(sa["ticker"].map(last_close))
    # 严禁以 open 假冒 preclose; 缺少真实交易所 preclose 时保持 preclose = prev_close(首日即 last_close), 不触发伪除权
    miss_pc = sa["preclose"].isna() | (sa["preclose"] <= 0)
    sa.loc[miss_pc, "preclose"] = sa.loc[miss_pc, "prev_close"]
    valid_r = (sa["prev_close"] > 0) & (sa["preclose"] > 0)
    sa["r"] = np.where(valid_r, sa["preclose"] / sa["prev_close"], 1.0)
    ev = sa[(sa["r"] - 1).abs() > EXRIGHT_TOL][["ticker", "date", "r"]]
    sa["qfq_factor"] = 1.0; sa["oshare"] = sa["ticker"].map(last_oshare); sa["turn"] = sa["turn_pct"] / 100.0
    cols = ["date", "ticker", "open", "high", "low", "close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    full = pd.concat([df.drop(columns=["adj_close"]), sa[cols]], ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    for tk, g in ev.groupby("ticker"):
        idx = full.index[full["ticker"] == tk]
        for _, e in g.sort_values("date").iterrows():
            m = idx[full.loc[idx, "date"] < e["date"]]
            full.loc[m, "qfq_factor"] = full.loc[m, "qfq_factor"] / e["r"]
    full["adj_close"] = full["close"] / full["qfq_factor"]
    full = full[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]]
    print(f"   停牌后复牌补拉: {len(stale)} 只候选, 补回 {sa['ticker'].nunique()} 只 {len(sa)} 行, 除权 {len(ev)} 起", flush=True)
    return full, len(sa)


def _discover_live_a_tickers(ref_date):
    """官方沪深交易所全量A股清单（3次请求，失败回退 baostock），返回 {ticker: list_date}。"""
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    found = {}
    try:
        import akshare as ak
        for fn, kw, ex in (
            (ak.stock_info_sh_name_code, {"symbol": "主板A股"}, "SH"),
            (ak.stock_info_sh_name_code, {"symbol": "科创板"}, "SH"),
            (ak.stock_info_sz_name_code, {"symbol": "A股列表"}, "SZ"),
        ):
            tdf = fn(**kw)
            ccol = next(c for c in tdf.columns if "代码" in c)
            dcol = next((c for c in tdf.columns if "上市日期" in c), None)
            for _, row in tdf.iterrows():
                c = str(row[ccol]).strip().zfill(6)
                if len(c) == 6 and c.isdigit():
                    ld = str(row[dcol])[:10] if dcol and pd.notna(row[dcol]) else ""
                    found[f"{c}.{ex}"] = ld if len(ld) == 10 and ld[4] == "-" else ""
    except Exception as e:
        print(f"   [WARN] 交易所新股发现异常({e})，尝试 baostock 回退", flush=True)
    if len(found) >= 4500:
        return found
    try:
        import baostock as bs
        _patch_baostock_recv()
        lg = bs.login()
        if lg and lg.error_code == "0":
            rs = bs.query_all_stock(day=ref_date)
            while rs.error_code == "0" and rs.next():
                c = rs.get_row_data()[0]
                if c.startswith(("sh.60", "sh.688", "sh.689", "sz.00", "sz.30")):
                    ex, num = c.split(".")
                    found.setdefault(f"{num}.{ex.upper()}", "")
            bs.logout()
    except Exception as e:
        print(f"   [WARN] baostock 新股回退异常({e})", flush=True)
    return found


def discover_and_backfill_new_ipos(df, last_ok, end):
    """自动发现并补全沪深新上市次新股（覆盖历史遗漏与当日首发）。返回 (new_df, n_added, today_new_tickers)。"""
    if os.environ.get("UNIVERSE_LIMIT"):
        return df, 0, []
    cap_dt = min(pd.Timestamp(end), last_ok)
    cap = cap_dt.date().isoformat()
    live_map = _discover_live_a_tickers(cap)
    if len(live_map) < 4500:
        print(f"   [WARN] 新股扫描清单偏小({len(live_map)})，跳过本轮新股补全", flush=True)
        return df, 0, []
    known = set(df["ticker"].unique())
    missing = {tk: ld for tk, ld in live_map.items() if tk not in known}
    if not missing:
        return df, 0, []
    hist_tks, today_tks = {}, []
    for tk, ld in sorted(missing.items()):
        if ld and ld > end:
            continue  # 尚未上市
        if ld and ld > cap:
            today_tks.append(tk)  # 今日首日上市，交给主拉数流程抓取首日收盘
        else:
            hist_tks[tk] = ld
    if not hist_tks:
        if today_tks:
            print(f"   新股发现: 今日首发 {len(today_tks)} 只将并入主拉数 {today_tks[:8]}", flush=True)
        return df, 0, today_tks
    starts = [ld for ld in hist_tks.values() if ld]
    min_start = min(starts) if starts else (cap_dt - pd.Timedelta(days=120)).date().isoformat()
    print(f"   新股自动补全: 发现 {len(hist_tks)} 只漏录次新 ({min_start}~{cap}): {sorted(hist_tks.keys())[:10]}", flush=True)
    got, failed = fetch_baostock(sorted(hist_tks.keys()), min_start, cap)
    if got.empty:
        print(f"   [WARN] 新股回补未拉到有效行 (failed={len(failed)})", flush=True)
        return df, 0, today_tks
    got["date"] = pd.to_datetime(got["date"])
    for c in ["open", "high", "low", "close", "volume", "amount", "turn_pct", "preclose"]:
        got[c] = pd.to_numeric(got[c], errors="coerce")
    got = got.dropna(subset=["close"]).drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"])
    got["turn"] = got["turn_pct"] / 100.0
    # 用有效交易日 volume/turn 中位数反推流通股本 oshare（与腾讯流通市值口径实测一致）
    valid_vt = got[(got["turn"] > 0) & (got["volume"] > 0)].copy()
    valid_vt["vt_osh"] = valid_vt["volume"] / valid_vt["turn"]
    osh_med = valid_vt.groupby("ticker")["vt_osh"].median()
    got["oshare"] = got["ticker"].map(osh_med)
    got["prev_close"] = got.groupby("ticker")["close"].shift(1)
    got["r"] = got["preclose"] / got["prev_close"]
    ev = got[got["prev_close"].notna() & ((got["r"] - 1).abs() > EXRIGHT_TOL)][["ticker", "date", "r"]]
    got["qfq_factor"] = 1.0
    for tk, g in ev.groupby("ticker"):
        idx = got.index[got["ticker"] == tk]
        for _, e in g.sort_values("date").iterrows():
            m = idx[got.loc[idx, "date"] < e["date"]]
            got.loc[m, "qfq_factor"] = got.loc[m, "qfq_factor"] / e["r"]
    got["adj_close"] = got["close"] / got["qfq_factor"]
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    full = pd.concat([df[cols], got[cols]], ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    print(f"   新股自动补全完成: 入库 {got['ticker'].nunique()} 只 {len(got)} 行 (除权 {len(ev)} 起, 未拉到 {len(failed)} 只)", flush=True)
    return full, len(got), today_tks


def _sync_universe_codes(full):
    """同步更新 data/cn_hk_price_db/universe_codes.json，保留原 industry 字典只增不丢。"""
    upath = os.path.join(os.path.dirname(DB), "universe_codes.json")
    try:
        old = json.load(open(upath, "r", encoding="utf-8")) if os.path.exists(upath) else {"codes": [], "industry": {}}
        codes = sorted(set(old.get("codes") or []) | {str(t).split(".")[0].zfill(6) for t in full["ticker"].unique()})
        if len(codes) > len(old.get("codes") or []):
            old["codes"] = codes
            tmp = upath + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(old, f, ensure_ascii=False)
            os.replace(tmp, upath)
            print(f"   universe_codes.json 已同步扩容至 {len(codes)} 只", flush=True)
    except Exception as e:
        print(f"   [WARN] universe_codes.json 同步异常: {e}", flush=True)


def write_db(full, t0, note):
    tmp = DB + ".tmp"
    full.to_parquet(tmp, index=False)
    chk = pd.read_parquet(tmp, columns=["date"])
    if len(chk) != len(full):
        die("临时文件读回行数不符, 不替换")
    os.replace(DB, DB + ".bak")
    os.replace(tmp, DB)
    _sync_universe_codes(full)
    print(f"[OK] {note}, 原文件备份为 a_daily.parquet.bak。耗时 {time.time()-t0:.0f}s", flush=True)

def main():
    t0 = time.time()
    # 2026-09-29: 备用源 baostock 全市场约 26 分钟, 手动补跑与 15:40 定时任务可能重叠, 两个写者会互相覆盖
    import fcntl
    global _LOCK
    _LOCK = None
    if not DRY:
        _LOCK = open(DB + ".lock", "w")
        try:
            fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("⛔ 另一个 cn_price_db_update 正在运行, 本次退出", flush=True)
            return
    # 2026-10-13: 整体看门狗。正常全市场 baostock 约 55 分钟, 超过 2.5 小时视为卡死, 报飞书后退出(不写库)
    import threading
    def _watchdog(why):
        print(f"⛔ {why}, 判定卡死, 未写库", flush=True)
        fs_alert(f"⛔[A股价格库] cn_price_db_update {why}, 判定卡死, 已退出未写库")
        os._exit(3)
    # 2026-10-17: 只计电脑醒着的时间(睡醒后连接断了由 fetch_baostock 重新登录续拉)。
    #   曾改成按墙钟计, 结果睡一觉醒来立刻判卡死退出, 白跑; 10-16 那次卡 22 小时实为醒着的时间不足 2.5 小时, 病根是断线后不重登录。
    _wd = threading.Thread(target=_wd_loop, args=(_watchdog,), daemon=True); _wd.start()
    end = target_end()
    print(f"[cn_price_db_update] DRY_RUN={DRY} 截止日={end}", flush=True)
    df = pd.read_parquet(DB)
    print(f"   读入 {len(df):,} 行 {df['ticker'].nunique()} 只", flush=True)

    cnt = df.groupby("date").size().sort_index()
    tail = cnt.tail(40)
    base = tail.max()
    complete = tail[tail >= base * COMPLETE_RATIO]
    last_ok = complete.index.max()
    drop = df["date"] > last_ok
    print(f"   最后完整交易日 {last_ok.date()} ({cnt[last_ok]} 只, 基准 {base}); 丢弃其后残行 {int(drop.sum()):,} 行", flush=True)
    df = df[~drop].copy()

    start = (last_ok + pd.Timedelta(days=1)).date().isoformat()
    cal_days = cn_trading_days_between(start, end) if start <= end else []
    if start > end or not cal_days:
        msg = "无需追加, 退出" if start > end else f"{start} 到 {end} 无新交易日(周末或节假日), 零网络/Baostock 查询正常退出"
        print(f"   {msg}", flush=True)
        return
    df, n_back = backfill_stale(df, last_ok, end)
    df, n_ipo, today_new_ipos = discover_and_backfill_new_ipos(df, last_ok, end)
    universe = sorted(set(df.loc[df["date"] == last_ok, "ticker"].unique()) | set(today_new_ipos))
    if os.environ.get("UNIVERSE_LIMIT"):   # 仅测试用(须配合 DRY_RUN): 抽样核对的 5 只 + 前 N 只, 覆盖基准改按池子大小
        if not DRY:
            die("UNIVERSE_LIMIT 只能与 DRY_RUN=1 同用")
        keep = ["600519.SH", "000001.SZ", "688758.SH", "300750.SZ", "601318.SH"]
        universe = sorted(set(keep) | set(universe[:int(os.environ["UNIVERSE_LIMIT"])]))
        base = len(universe)
    print(f"   追加区间 {start} 到 {end}, 股票池 {len(universe)} 只(取最后完整日在库者)", flush=True)

    src = "tencent_batch"
    new, failed = pd.DataFrame(), list(universe)
    live_dt = _probe_tencent_live_date()
    gap_days = (pd.Timestamp(end) - last_ok).days
    can_fast_batch = (live_dt == end) and (gap_days <= 3 or (cal_days == [end]))
    if os.environ.get("IFIND_ENABLED") == "1":
        src = "iFinD"
        try:
            new, failed = fetch_ifind(universe, start, end)
            ifind_err = None if (len(new) or not failed) else f"整批失败 {len(failed)} 只"
        except Exception as e:
            new, failed, ifind_err = pd.DataFrame(), list(universe), f"{type(e).__name__}: {str(e)[:120]}"
        if ifind_err:
            print(f"   ⛔ iFinD 不可用({ifind_err}), 切并发主源", flush=True)
            new = pd.DataFrame()
    if new.empty and can_fast_batch:
        src = "tencent_batch"
        t_pull = time.time()
        new, failed = fetch_tencent_batch(universe, end)
        print(f"   tencent_batch 并发拉取 {len(new):,}/{len(universe)} 只 (未返回 {len(failed)} 只), 耗时 {time.time()-t_pull:.1f}s", flush=True)
        if len(new) < base * COMPLETE_RATIO:
            print(f"   [WARN] tencent_batch 覆盖不足 ({len(new)}<{int(base*COMPLETE_RATIO)}), 自动回退 baostock", flush=True)
            new = pd.DataFrame()
    if new.empty:
        src = "baostock"
        print(f"   切换 baostock 兜底源 (live_dt={live_dt}, gap_days={gap_days})", flush=True)
        new, failed = fetch_baostock(universe, start, end)
    if new.empty and not failed:
        # ⛔2026-09-29: 原来这里直接当"节假日"退出。免费源收盘后未结算时也是全部返回空, 会被误判成节假日静默跳过。
        td = cal_days if cal_days else trade_days(start, end)
        if td:
            fs_alert(f"⛔[A股价格库] {src} 对交易日 {td} 还没有数据(未结算), 本次未写库, 库仍停在 {last_ok.date()}, 下次运行再补")
            print(f"   ⛔ 区间内有交易日 {td} 但 {src} 尚无数据(未结算), 未写库", flush=True)
            return
        if td is None:
            die(f"{src} 未返回数据且交易日历取不到, 无法判断是节假日还是未结算")
        print(f"   {start} 到 {end} 无新交易日(周末或节假日), 正常退出", flush=True)
        return
    if new.empty:
        die(f"{src} 未返回任何行且有 {len(failed)} 只失败, 疑似接口或网络故障")
    new["date"] = pd.to_datetime(new["date"])
    for c in ["open", "high", "low", "close", "volume", "amount", "turn_pct", "preclose"]:
        new[c] = pd.to_numeric(new[c], errors="coerce")
    new = new.drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"])
    print(f"   {src} 返回 {len(new):,} 行; 整只未返回 {len(failed)} 只", flush=True)
    if failed:
        print(f"   未返回样例 {failed[:10]}", flush=True)

    # 逐日覆盖校验
    per = new.groupby("date").size()
    print("   新日期行数:", {d.date().isoformat(): int(n) for d, n in per.items()}, flush=True)
    bad = per[per < base * COMPLETE_RATIO]
    trimmed = []
    # ⛔2026-09-29: 免费源收盘后结算慢, 末尾一两天覆盖不足是常态。只裁掉"末尾连续"的不足日, 前面完整的照写;
    #   不足日若夹在完整日之间(中间缺口), 说明拉数本身有问题, 仍整批不写。
    while len(bad) and bad.index.max() == per.index.max():
        dmax = per.index.max(); trimmed.append(dmax.date().isoformat())
        new = new[new["date"] != dmax]; per = per.drop(dmax); bad = bad.drop(dmax)
    if len(bad):
        die(f"覆盖不足(中间缺口), 不写库: {({d.date().isoformat(): int(n) for d, n in bad.items()})}", 3)
    if trimmed:
        print(f"   末尾未结算日已裁掉, 下次运行再补: {trimmed}", flush=True)
    if new.empty:
        fs_alert(f"⛔[A股价格库] {src} 尚无完整的新交易日(未结算: {trimmed}), 本次未写库, 库仍停在 {last_ok.date()}")
        print("   无完整新交易日可写, 退出", flush=True)
        return

    # 除权识别与因子回溯
    last_close = df.sort_values("date").groupby("ticker")["close"].last()
    last_oshare = df.sort_values("date").groupby("ticker")["oshare"].last()
    new["prev_close"] = new.groupby("ticker")["close"].shift(1)
    new["prev_close"] = new["prev_close"].fillna(new["ticker"].map(last_close))
    new["r"] = new["preclose"] / new["prev_close"]
    ev = new[(new["r"] - 1).abs() > EXRIGHT_TOL][["ticker", "date", "r"]].copy()
    if src == "tencent_batch" and len(ev) > 0:
        ev = _verify_exrights_cross_source(ev, new)
    print(f"   识别除权除息事件 {len(ev)} 起" + (f": {ev.head(12).to_dict('records')}" if len(ev) else ""), flush=True)

    new["qfq_factor"] = 1.0
    new["turn"] = new["turn_pct"] / 100.0
    new["oshare"] = new["ticker"].map(last_oshare)
    miss_osh = new["oshare"].isna() & (new["turn"] > 0) & (new["volume"] > 0)
    if miss_osh.any():
        new.loc[miss_osh, "oshare"] = new.loc[miss_osh, "volume"] / new.loc[miss_osh, "turn"]
    out_new = new[["date", "ticker", "open", "high", "low", "close", "volume", "amount", "oshare", "turn", "qfq_factor"]].copy()

    full = pd.concat([df.drop(columns=["adj_close"]), out_new], ignore_index=True)
    if len(ev):
        full = full.sort_values(["ticker", "date"]).reset_index(drop=True)
        for tk, g in ev.groupby("ticker"):
            idx = full.index[full["ticker"] == tk]
            for _, e in g.sort_values("date").iterrows():
                m = idx[full.loc[idx, "date"] < e["date"]]
                full.loc[m, "qfq_factor"] = full.loc[m, "qfq_factor"] / e["r"]
    full["adj_close"] = full["close"] / full["qfq_factor"]
    full = full[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]]
    full = full.sort_values(["ticker", "date"]).reset_index(drop=True)

    # 校验
    newpart = full[full["date"] > last_ok]
    if newpart["close"].isna().any():
        die("新数据 close 有空值")
    lastd = newpart["date"].max().date().isoformat()
    samp = ["600519.SH", "000001.SZ", "688758.SH", "300750.SZ", "601318.SH"]
    mism = []; checked = 0
    for tk in samp:
        row = newpart[(newpart["ticker"] == tk) & (newpart["date"] == newpart["date"].max())]
        if row.empty:
            continue
        if src == "tencent_batch":
            tc = sina_close(tk, lastd); anchor = "新浪"
            if tc is None:
                tc = tencent_close(tk, lastd); anchor = "腾讯"
        else:
            tc = tencent_close(tk, lastd); anchor = "腾讯"
            if tc is None:
                tc = sina_close(tk, lastd); anchor = "新浪"
        v = float(row["close"].iloc[0])
        ok = tc is not None and abs(tc - v) < 0.011
        print(f"   抽样 {tk} {lastd} {src}={v} {anchor}={tc} {'✓' if ok else '⛔'}", flush=True)
        if tc is not None and not ok:
            mism.append(tk)
        if ok:
            checked += 1
    if mism:
        die(f"抽样收盘价与锚点不一致: {mism}")
    if checked < 3:
        die(f"抽样只核对上 {checked} 只(腾讯与新浪锚点都取不到), 不能确认新数据正确")
    print(f"   合并后 {len(full):,} 行, 新增 {len(newpart):,} 行, 覆盖到 {lastd}", flush=True)

    if DRY:
        print(f"[DRY_RUN] 校验全部通过, 未写库。耗时 {time.time()-t0:.0f}s", flush=True)
        return
    tmp = DB + ".tmp"
    full.to_parquet(tmp, index=False)
    chk = pd.read_parquet(tmp, columns=["date"])
    if len(chk) != len(full):
        die("临时文件读回行数不符, 不替换")
    os.replace(DB, DB + ".bak")
    os.replace(tmp, DB)
    _sync_universe_codes(full)
    print(f"[OK] 已写库, 原文件备份为 a_daily.parquet.bak。耗时 {time.time()-t0:.0f}s", flush=True)
    if (src not in ("iFinD", "tencent_batch")) or trimmed:
        fs_alert(f"⛔[A股价格库] 已用 {src} 补到 {lastd}" + (f", 未结算待补: {trimmed}" if trimmed else ""))


if __name__ == "__main__":
    main()
