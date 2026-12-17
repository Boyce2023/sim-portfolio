#encoding:gbk
"""
V22.0 中金大 QMT「模拟交易」1分钟验收脚本 (零磁盘 / 零外网 / 仅测 000001.SZ 100股)
================================================================================
验收 4 件事:
  1. run_time("1nSecond") 每秒定时器在中金大 QMT 模型交易中是否正常触发
  2. get_full_tick(["000001.SZ"]) 实时盘口字段名(lastPrice/high/open/bidPrice/askVol)实测核验
  3. 条件触发逻辑是否精准只发 1 次(幂等不重发)
  4. 当 QMT 运行模式为「模拟」且把下面 SEND_SIM_PASSORDER 改为 True 时, 验证 passorder 模拟信号弹出
注意:
  - 请务必在顶部「模型交易」->「新建模拟交易」中运行, 确认「运行模式」一列显示为「模拟」!
  - 本脚本硬锁 000001.SZ 且最多 100 股, 绝不碰账户里其他任何持仓(如 301306)!
"""
from datetime import datetime

ACCOUNT_ID = "18890995"
TEST_CODE = "000001.SZ"          # 仅用平安银行做行情与模拟信号验收
TEST_SHARES = 100                # 硬锁 100 股, 绝不全仓
SEND_SIM_PASSORDER = False       # 第1遍先保持 False(只验行情和定时); 确认界面是「模拟」后可改 True 验 passorder


def _log(msg):
    print("[{0}][V22_SIM_VERIFY] {1}".format(datetime.now().strftime("%H:%M:%S"), msg))


def on_sim_timer(ContextInfo):
    ContextInfo._tick_cnt += 1
    if ContextInfo._tick_cnt > 8:
        # 打满 8 次心跳后静默, 避免刷屏
        if not ContextInfo._done_logged:
            ContextInfo._done_logged = True
            _log("=== 1分钟模拟验收全部完成 (共8次秒级心跳) ===")
        return

    try:
        ticks = ContextInfo.get_full_tick([TEST_CODE])
        tk = ticks.get(TEST_CODE) if isinstance(ticks, dict) else None
    except Exception as e:
        _log("ERR get_full_tick failed: {0}".format(e))
        return

    if not tk:
        _log("心跳#{0} | get_full_tick 返回空 (若在11:30至13:00午休属正常, 13:00开盘后会有实时数)".format(
            ContextInfo._tick_cnt))
        return

    if ContextInfo._tick_cnt == 1:
        _log("心跳#1 | 盘口原始键名: {0}".format(sorted(list(tk.keys()))))

    last_px = float(tk.get("lastPrice", 0) or 0)
    high_px = float(tk.get("high", 0) or 0)
    open_px = float(tk.get("open", 0) or 0)
    bids = tk.get("bidPrice") or []
    asks = tk.get("askVol") or []
    bid1 = float(bids[0]) if len(bids) > 0 else 0.0
    ask1v = float(asks[0]) if len(asks) > 0 else -1.0
    _log("心跳#{0} | {1} last={2:.2f} open={3:.2f} high={4:.2f} bid1={5:.2f} ask1Vol={6}".format(
        ContextInfo._tick_cnt, TEST_CODE, last_px, open_px, high_px, bid1, ask1v))

    # 第 3 秒触发一次模拟买单测试 (只触发1次)
    if ContextInfo._tick_cnt == 3 and (not ContextInfo._sim_ordered) and last_px > 0:
        ContextInfo._sim_ordered = True
        limit_px = round(last_px, 2)
        if not SEND_SIM_PASSORDER:
            _log("[模拟演练-未调passorder] 条件触发成功! 拟买 {0} {1}股 限价={2:.2f} (确认界面为「模拟」后把 SEND_SIM_PASSORDER 改 True 可再验信号栏)".format(
                TEST_CODE, TEST_SHARES, limit_px))
        else:
            passorder(23, 1101, ACCOUNT_ID, TEST_CODE, 11, limit_px,
                      TEST_SHARES, "V22_SIM_TEST", 2, ContextInfo)
            _log("[已发模拟passorder] BUY {0} {1}股 限价={2:.2f} -> 请看下方「交易信号」栏, 且「委托」应为0笔!".format(
                TEST_CODE, TEST_SHARES, limit_px))


def init(ContextInfo):
    ContextInfo.set_account(ACCOUNT_ID)
    ContextInfo._tick_cnt = 0
    ContextInfo._sim_ordered = False
    ContextInfo._done_logged = False
    try:
        ContextInfo.set_universe([TEST_CODE])
    except Exception:
        pass
    _log("启动成功 | 验收标的={0} | SEND_SIM_PASSORDER={1} | 等待每秒心跳...".format(
        TEST_CODE, SEND_SIM_PASSORDER))
    ContextInfo.run_time("on_sim_timer", "1nSecond", "2026-01-01 09:25:00")


def handlebar(ContextInfo):
    pass
