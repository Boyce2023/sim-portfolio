#encoding:gbk
r"""
S4.0 (AutoJSON + L24-L70 Manual Fallback) 中金财富大 QMT 全自动读单实盘执行器
=============================================================================
基于 V24.0 R31 & V25.0 模块化生产内核完整升级, 新增 Mac->Windows 自动读 JSON 极速预埋闭环:
  1. 顶部新增 4 大极简安全开关:
     - DRY_RUN = False (S4.0实盘真单已由Buwen显式授权开启; 改True可切回演练)
     - AUTO_JSON_ENABLED = False (路线1默认总闸: False=纯剪贴板参数块模式/零读盘; True=自动读本地JSON)
     - AUTO_JSON_PATH = r"C:\qmt_state\daily_order_signal.json"
     - AUTO_JSON_MANUAL_OVERRIDE = False (True 或手工填写 BUY_CODE/SELL_CODE 时手工优先)
  2. 6 重铁锁防护 (绝不乱买 / 绝不重买 / 绝不买隔夜旧单):
     [锁1] trade_date == 当日系统日期 (隔日 JSON 直接拒读)
     [锁2] generated_at_cst 必须在当日 09:25:00 之后 (拦截盘前/昨日测试档)
     [锁3] signal_id 持久化幂等锁 (本地 state 记录已消费 signal_id, 重启不重买)
     [锁4] 时窗限制 (09:25:00-09:29:50 预埋 / 09:30:30 后拒绝补发过时 OPEN_DIRECT / 换仓 09:35:00 止追)
     [锁5] 完整 JSON Schema 与字段校验 (OPEN_DIRECT 须 BUY_OPEN_REF_PX>0 且 BUY_LIMIT_PX>0, code 合法)
     [锁6] 清晰结构化日志 [AUTO_JSON] 已于 09:25:xx 加载今日信号 ... (DRY_RUN=True/False)
  3. 严格兼容 Python 3.6.8 与 GBK 编码; 零外网请求; S4.0 实盘 DRY_RUN 默认 False
"""
from datetime import datetime
import json
import math
import os

# ==================== 每日参数区 (S4.0 V25.4 路线1纯剪贴板直贴模式; AUTO_JSON_ENABLED=False) ====================
_PARAM_BLOCK_START_GUARD = "V254_START"  # 剪贴板首行哨兵(严禁漏贴, 启动0.1秒校验防NameError)
DRY_RUN = False                   # 实盘真单已由Buwen于2026-12-04显式授权开启; 改True可切回演练
AUTO_JSON_ENABLED = False         # 路线1总闸: False=纯剪贴板直贴参数块模式(大QMT全盘零读文件); True=读本地JSON
AUTO_JSON_PATH = r"C:\qmt_state\daily_order_signal.json"  # 本机同步路径(严禁直接读UNC防QMT Forbidden fileIO)
AUTO_JSON_MANUAL_OVERRIDE = False # True=强制手工优先; False下若顶部填了BUY_CODE/SELL_CODE仍以手工优先
ACCOUNT_ID = '18890995'           # 中金财富普通股票资金账号 (勿填客户号 23270291)
TRADE_DATE = '2026-12-22'         # 当日交易日锁 (AUTO_JSON成功加载后自动刷新为当日YYYY-MM-DD)

# --- [模块 A] 买入任务 (不买则 BUY_MODE = "NONE") ---
BUY_MODE = 'NONE'                 # "NONE" | "OPEN_DIRECT"(直买) | "BREAKOUT"(盘中突破) | "BASKET"(反攻篮子)
BUY_STRATEGY = 's_2to3'           # s_1to2|s_2to3|s_3to4|s_4to5|s_high|s_20cm|s_20cm_deepopen|s_5ban|s_duli_20cm|s_fangong|s_duli_4b|s_duli_kayidong (s_pry已退役)
BUY_CODE = ''                     # 单票代码加后缀, 如 "002651.SZ" / "688592.SH"
BUY_TRIGGER_PX = 0.0              # 突破触发价 (BREAKOUT 专用, 现价>=此价瞬间笼子顶格扫入)
BUY_LIMIT_PX = 0.0                # 买单涨停上限价 (直买/突破均填今日涨停价)
BUY_OPEN_REF_PX = 0.0             # 开盘参考价 (09:25正式开盘价; OPEN_DIRECT必填, <=0硬拦截防盲扫涨停)
BUY_OPEN_MAX_CHASE_PCT = 3.5      # 直买最高容忍溢价% (09:30后有效; 5年实证+3.5%最优)
BUY_OPEN_PRE_BURY = True          # True(默认)=09:26黄金+1.5%(+0.06)预埋+09:30双保险A/B; False=09:30实时ask1
BUY_CANCEL_HHMM = 0               # 超时撤单时间 (0=按BUY_STRATEGY自动推导: s_1to2/s_high=1130, s_3to4=1030)
BUY_CASH_RATIO = 0.995            # 单仓资金使用比例 (自动预留手续费缓冲)
BUY_MIN_CASH = 20000.0            # 最低资金门槛(元): 防旧股未回笼前拿零头乱买
BUY_MAX_CASH = 0.0                # 小额试单上限(元): 0=不限按BUY_CASH_RATIO全仓, >0=单笔/总预算上限如5000.0
BUY_FIXED_SHARES = 0              # 强制指定买入股数: 0=按资金算, >0=买指定股数(校验科创板>=200与主板100整数倍)
BUY_BASKET = []                   # 第8策略反攻Top3篮子, 如 ["300085.SZ", "300461.SZ", "688502.SH"]
BUY_BASKET_REF = {}               # 反攻各股参数: {"300085.SZ": {"open": 25.0, "zt": 30.0}, ...}
BUY_BASKET_MAX_CHASE_PCT = 3.0    # 反攻篮子最大容忍追价% (启用09:26+1.5%预埋+09:30:03保险B上限+3.0%)
BUY_SWAP_INCREMENTAL = True       # True=边卖边买滚动追加换仓; False=旧模式严格等旧仓100%清零且资金回笼再买
BUY_SWAP_MIN_SLICE_CASH = 10000.0 # 边卖边买单次最小触发回笼资金门槛(元), 防碎单多交5元佣金底费
BUY_BREAKOUT_CHASE_ONCE = True    # True=BREAKOUT盘中突破单发出>=3秒仍未全成且穿价踏空时, 撤旧单单次补追

# --- [模块 B] 持仓卖出守卫 (无持仓则 SELL_CODE = "" 且 SELL_BASKET = []) ---
SELL_CODE = '300508.SZ'           # 单票在持代码加后缀, 如 "600722.SH"
SELL_STRATEGY = 's_5ban'          # s_1to2|s_2to3|s_3to4|s_4to5|s_high|s_20cm|s_20cm_deepopen|s_5ban|s_duli_20cm|s_fangong|s_duli_4b|s_duli_kayidong|s_pry(仅兼容卖出)
SELL_PRE_CLOSE = 54.85            # 昨日收盘价
SELL_ZT_PX = 65.82                # 今日涨停价 (0且昨收>0时自动按板块10%/20%精准四舍五入推导, 保护一字板)
SELL_0925_CUT_BELOW = 0.0         # 早盘低开破位斩仓线: open<=此价早盘清仓 (0=关, 9999=开盘必清)
SELL_0925_TP_ABOVE = 0.0          # 早盘极高开止盈线: open>=此价且非一字早盘直接止盈 (0=关)
SELL_PRE_LIMIT_TP_PX = 0.0        # 盘前预挂固定限价止盈价 (高开越过此线且未封板立即按笼子底格兑现)
SELL_1030_VWAP_CUT = False        # 一进二专属: 10:30:00-10:30:20单次快照, 未封板且last<VWAP弱斩
SELL_1430_ZHA_BAN_RUN = False     # 一进二专属: 10:30封死涨停, 14:30后炸板抢跑
SELL_1430_REQUIRE_1030_ZT = True  # True=严格校验10:30已封死; False=晚于10:30启动时按high>=zt兼容判定
SELL_GUARD_START_HHMM = 0         # 护利监控生效时间 (1345; 填0关闭护利监控)
SELL_GUARD_ACTIVATE_PCT = 8.5     # 护利激活线: 日内最高涨幅>=+8.5%
SELL_GUARD_FLOOR_PCT = 6.5        # 护利回落线: 二进三=6.5, 四进五高风=6.5/低风=5.0, 三进四V23.2高风=8.0/低风=6.5
SELL_1455_MODE = 'NONE'           # "NONE" | "CLOSE_NOT_ZT" | "KEEP_TRUE_YANG" | "DROP_1_5" | "CLOSE_1345_NOT_ZT" | "CLOSE_FORCE" | "FORCE_1454_SWAP"
SELL_1455_YANG_MIN_PCT = 0.0      # KEEP_TRUE_YANG 最小涨幅要求 (二进三/三进四/四进五=0.0; 一进二3板=2.0)
SELL_1455_YANG_SUBMODE = "AUTO"   # "AUTO" | "PURE_YANG"(高标last>open) | "BOARD_YANG" | "PCT_ONLY"
SELL_BASKET = []                  # 第8策略反攻卖出篮子, 如 ["300085.SZ", "300461.SZ", "688502.SH"]
SELL_BASKET_MODE = "OPEN_CLEAR"   # "OPEN_CLEAR"(冲突09:25一键全清让路) | "CLOSE_CLEAR"(第5天14:55尾盘全清)
SELL_BASKET_REF = {}              # 可选各股昨收/涨停价: {"300085.SZ": {"pre_close": 25.0, "zt": 30.0}, ...}
SELL_OPEN_DELAY_SEC = 3           # V25.4 开盘卖单起始观察/首发秒数(09:30:00+N秒, 默认3s; prebury为0)
SELL_OPEN_UPTREND_MAX_SEC = 0     # V25.4 开盘bid1 3s上行续持拐头卖上限秒数(0=关; 纯清仓60/换仓15/迫板0)
SELL_OPEN_INIT_LEVEL = "bid2"     # V25.4 卖单首发档位: "prebury"|"bid1"|"bid2"|"bid3"|"bid5"|"cage_floor"
SELL_CHASE_STEP_SEC = 6           # V25.4 卖单未成撤追步长(秒, 默认6s替代原12s, 逐档下移至cage_floor)
SELL_HARD_FLOOR_SEC = 12          # V25.4 卖单硬清兜底秒数(自首单触发满N秒强制切cage_floor, 0=不提前硬切)
SELL_LINKED_BO_WARN_PCT = -1.0    # V25.4 BREAKOUT联动卖老仓警戒距(%): <0关; 0.0=触价瞬间即卖; >0(如1.0)=近触价即卖

# --- [模块 C] V23.2 盘中分时卖点深化开关 (严格物理隔离: 仅作用于 s_3to4 / s_20cm / s_2to3) ---
SELL_V232_3TO4_ENABLED = False    # 总开关(s_3to4专属): risk7>=1剥离首阴豁免 + >=10:00二次炸板破均价 + 13:45护利+6.5%/+8.0%
SELL_3TO4_RISK7_CNT = 0           # s_3to4 7项风险因子命中数 (0=低风险底线+6.5%保留首阴豁免; >=1=底线+8.0%并剥离14:55首阴豁免)
SELL_3TO4_REOPEN_START_HHMM = 1000  # s_3to4 二次炸板破均价监控起始时间
SELL_3TO4_REOPEN_CNT_MIN = 2      # s_3to4 最小开板次数 (>=2 且 last<VWAP 卖出)

SELL_V232_20CM_ENABLED = False    # 总开关(s_20cm/s_20cm_deepopen专属): >=13:15峰值>=+8%回撤>=3.5pp且破均价锁盈(限价止盈优先)
SELL_20CM_TRAIL_START_HHMM = 1315 # s_20cm 午后动态锁盈起始时间
SELL_20CM_TRAIL_ARM_PCT = 8.0     # s_20cm 日内相对昨收最高涨幅激活门槛 (%)
SELL_20CM_TRAIL_DD_PP = 3.5       # s_20cm 自日内最高涨幅回撤百分点门槛 (pp)

SELL_V232_2TO3_ENABLED = False    # 总开关(s_2to3专属): D3不涨停>=10:30连破4根5m均价 + 全体>=13:30连破3根5m均价且<=-2%
SELL_2TO3_BUY_DAY_SEALED = True   # s_2to3 买入日(D3)是否封死涨停 (False=次日不涨停触发10:30连破4根5m均价先撤; True=封板连板期)
SELL_2TO3_HOLD_DAY = 1            # s_2to3 持仓天数 (买入次日=1; 仅 hold_day==1 且不涨停走10:30连破4根5m均价)
SELL_2TO3_UNSEAL_HHMM = 1030      # s_2to3 未涨停股破均价监控起始时间
SELL_2TO3_UNSEAL_BARS = 4         # s_2to3 未涨停股连续5m破均价根数 (>=4)
SELL_2TO3_PM_HHMM = 1330          # s_2to3 全体持仓午后走弱监控起始时间
SELL_2TO3_PM_BARS = 3             # s_2to3 全体持仓连续5m破均价根数 (>=3)
SELL_2TO3_PM_MAX_PCT = -2.0       # s_2to3 全体持仓午后走弱实时涨幅上限 (%)

# --- [模块 D] V25.5 早盘直贴原生尾盘独立四板条件单 (AUTO_JSON_ENABLED=False 也生效) ---
TAIL_D4B_CANDS = [('002045.SZ', 14.81, 58.64)] # 09:25预填洁净4板 [(qcode, prev_close, real_free_mcap_yi), ...]; 非ON则空
TAIL_D4B_REAL_TURN_MIN = 40.0     # 14:54真实自由流通换手率下限% (amount/1e8/real_free_mcap_yi*100)
TAIL_D4B_PARK_SWAP = True         # True=仅当在持SELL_CODE为合规停泊仓时启用14:54 FORCE_1454_SWAP换入
_PARAM_BLOCK_END_GUARD = "V254_END"  # 剪贴板尾行哨兵(严禁漏贴, 启动0.1秒校验防NameError)
# =================================================================================

SELL_V232_DULI_20CM_ENABLED = False                     # 独立20cm盘中锁盈显式开关(默认False保持D2至D8隔离, S4.2显式开启才启用)
LOG_MIRROR_PATH = r"\\tsclient\qmt_bridge\s4_live.log"  # 纯wb单向写回Mac日志, 严禁rb读取
LOG_MIRROR_FORCE_WRITE = False                          # 测试沙盒开关: True时在非Windows也写入LOG_MIRROR_PATH

_REQUIRED_PARAM_BLOCK_KEYS = (
    "_PARAM_BLOCK_START_GUARD", "_PARAM_BLOCK_END_GUARD",
    "DRY_RUN", "AUTO_JSON_ENABLED", "AUTO_JSON_PATH", "AUTO_JSON_MANUAL_OVERRIDE",
    "ACCOUNT_ID", "TRADE_DATE",
    "BUY_MODE", "BUY_STRATEGY", "BUY_CODE", "BUY_TRIGGER_PX", "BUY_LIMIT_PX",
    "BUY_OPEN_REF_PX", "BUY_OPEN_MAX_CHASE_PCT", "BUY_OPEN_PRE_BURY", "BUY_CANCEL_HHMM",
    "BUY_CASH_RATIO", "BUY_MIN_CASH", "BUY_MAX_CASH", "BUY_FIXED_SHARES",
    "BUY_BASKET", "BUY_BASKET_REF", "BUY_BASKET_MAX_CHASE_PCT",
    "BUY_SWAP_INCREMENTAL", "BUY_SWAP_MIN_SLICE_CASH", "BUY_BREAKOUT_CHASE_ONCE",
    "SELL_CODE", "SELL_STRATEGY", "SELL_PRE_CLOSE", "SELL_ZT_PX",
    "SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE", "SELL_PRE_LIMIT_TP_PX",
    "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN", "SELL_1430_REQUIRE_1030_ZT",
    "SELL_GUARD_START_HHMM", "SELL_GUARD_ACTIVATE_PCT", "SELL_GUARD_FLOOR_PCT",
    "SELL_1455_MODE", "SELL_1455_YANG_MIN_PCT", "SELL_1455_YANG_SUBMODE",
    "SELL_BASKET", "SELL_BASKET_MODE", "SELL_BASKET_REF",
    "SELL_OPEN_DELAY_SEC", "SELL_OPEN_UPTREND_MAX_SEC", "SELL_OPEN_INIT_LEVEL", "SELL_CHASE_STEP_SEC",
    "SELL_HARD_FLOOR_SEC", "SELL_LINKED_BO_WARN_PCT",
    "SELL_V232_3TO4_ENABLED", "SELL_3TO4_RISK7_CNT", "SELL_3TO4_REOPEN_START_HHMM", "SELL_3TO4_REOPEN_CNT_MIN",
    "SELL_V232_20CM_ENABLED", "SELL_20CM_TRAIL_START_HHMM", "SELL_20CM_TRAIL_ARM_PCT", "SELL_20CM_TRAIL_DD_PP",
    "SELL_V232_2TO3_ENABLED", "SELL_2TO3_BUY_DAY_SEALED", "SELL_2TO3_HOLD_DAY",
    "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_UNSEAL_BARS", "SELL_2TO3_PM_HHMM", "SELL_2TO3_PM_BARS", "SELL_2TO3_PM_MAX_PCT",
    "TAIL_D4B_CANDS", "TAIL_D4B_REAL_TURN_MIN", "TAIL_D4B_PARK_SWAP",
)


def _check_param_block_integrity():
    """V25.4 剪贴板参数块首尾哨兵校验: 防漏贴/错位引发09:25裸NameError"""
    g = globals()
    missing = [k for k in _REQUIRED_PARAM_BLOCK_KEYS if k not in g]
    bad = []
    if g.get("_PARAM_BLOCK_START_GUARD") != "V254_START":
        bad.append("首哨兵_PARAM_BLOCK_START_GUARD缺失或被改写(当前={0})".format(repr(g.get("_PARAM_BLOCK_START_GUARD"))))
    if g.get("_PARAM_BLOCK_END_GUARD") != "V254_END":
        bad.append("尾哨兵_PARAM_BLOCK_END_GUARD缺失或被改写(当前={0})".format(repr(g.get("_PARAM_BLOCK_END_GUARD"))))
    if missing:
        bad.append("缺失参数字段({0}项): {1}".format(len(missing), ", ".join(missing[:12])))
    return bad

STRAT_TAG = "V23_SEMI_AUTO"
BUY_TAG = "V23_SEMI_AUTO_B"
BUY_CHASE_TAG = "V23_SEMI_AUTO_B_CH"
SELL_TAG = "V23_SEMI_AUTO_S"
TP_TAG = "V23_PRE_TP"

_CANCELABLE_STATUSES = (48, 49, 50, 55)
_ACTIVE_ORDER_STATUSES = (48, 49, 50, 51, 52, 55)
_ACTIVE_OR_UNKNOWN_STATUSES = (48, 49, 50, 51, 52, 55, 255)
_CLOSING_HOLD_STATUSES = (50, 55)
_CLOSING_TRANSIT_STATUSES = (48, 49, 51, 52, 255)
_ACTIVE_OR_FILLED_STATUSES = (48, 49, 50, 51, 52, 53, 55, 56, 255)

_VALID_BUY_MODES = ("NONE", "OPEN_DIRECT", "BREAKOUT", "BASKET", "TAIL_DIRECT")
_VALID_BUY_STRATEGIES = (
    "s_1to2", "s_2to3", "s_3to4", "s_4to5",
    "s_high", "s_20cm", "s_20cm_deepopen", "s_5ban", "s_duli_20cm", "s_fangong", "s_duli_4b",
    "s_duli_kayidong",
)
_VALID_SELL_STRATEGIES = _VALID_BUY_STRATEGIES + ("s_pry",)
_VALID_STRATEGIES = _VALID_SELL_STRATEGIES
_VALID_1455_MODES = ("NONE", "CLOSE_NOT_ZT", "KEEP_TRUE_YANG", "DROP_1_5", "CLOSE_1345_NOT_ZT", "CLOSE_FORCE", "FORCE_1454_SWAP")
_VALID_YANG_SUBMODES = ("AUTO", "PURE_YANG", "BOARD_YANG", "PCT_ONLY")
_VALID_SELL_BASKET_MODES = ("OPEN_CLEAR", "CLOSE_CLEAR")
_VALID_SELL_INIT_LEVELS = ("prebury", "bid1", "bid2", "bid3", "bid5", "cage_floor")


def _new_buy_slot():
    return {
        "sent": False,
        "sent_ts": 0,
        "retry_cnt": 0,
        "send_err_cnt": 0,
        "last_err_ts": 0,
        "canceled": False,
        "done": False,
        "handled_oids": {},
        "ref_warned": False,
        "skip_warned": False,
        "skip_warned_key": "",
        "pre_bury_logged": False,
        "retry_exhausted": False,
        "committed_cash": 0.0,
        "committed_cash_gross": 0.0,
        "pre_buried": False,
        "pre_bury_px": 0.0,
        "pre_bury_shares": 0,
        "pre_bury_budget": 0.0,
        "open_ref_px": 0.0,
        "max_chase_pct": 0.0,
        "limit_px": 0.0,
        "chase_used": False,
        "chase_pending": False,
        "chase_mode": False,
        "chase_ts": 0,
        "chase_cancel_retry": 0,
        "chase_thaw_ts": 0,
        "chase_rem_budget": 0.0,
        "chase_rem_fixed": 0,
        "filled_amt_acc": 0.0,
        "pre_chase_filled": 0,
        "order_error_pending": False,
        "order_error_ts": 0,
        "retry_thaw_need": 0.0,
        "retry_thaw_ts": 0,
        "pre_filled_amt": 0.0,
        "pre_filled_reconciled": 0.0,
        "sent_limit_px": 0.0,
        "swap_batch_cnt": 0,
        "swap_filled_shares": 0,
        "swap_filled_amt": 0.0,
        "swap_in_progress": False,
        "swap_last_batch_ts": 0,
        "swap_batch_filled_base": 0,
        "swap_batch_amt_base": 0.0,
        "swap_final_sent": False,
        "dry_swap_spent": 0.0,
        "cash_freeze_pending": False,
        "pending_freeze_amt": 0.0,
        "freeze_ref_avail": 0.0,
        "freeze_ref_sold": 0.0,
        "cash_freeze_lag_ticks": 0,
        "cash_freeze_lag_start_dt": None,
        "bo_hb_last_ts": 0,
        "slippage_checked": False,
    }


def _new_sell_slot():
    return {
        "pre_tp_sent": False,
        "pre_tp_sent_ts": 0,
        "pre_tp_retry_cnt": 0,
        "pre_tp_canceled": False,
        "pre_tp_zt_warned": False,
        "pre_tp_error_pending": False,
        "pre_tp_error_ts": 0,
        "pre_tp_send_err_cnt": 0,
        "pre_tp_last_err_ts": 0,
        "sell_active": False,
        "sell_done": False,
        "sell_reason": "",
        "sell_attempts": 0,
        "sell_reject_cnt": 0,
        "sell_send_err_cnt": 0,
        "sell_last_ts": 0,
        "sell_last_send_failed": False,
        "sell_error_pending": False,
        "sell_error_ts": 0,
        "thaw_miss_cnt": 0,
        "guard_armed": False,
        "vwap_checked_1030": False,
        "zt_at_1030": False,
        "tail_watching_logged": False,
        "saw_pos": False,
        "peak_pos": 0,
        "base_sold_vol": 0,
        "zero_pos_streak": 0,
        "offline_warned": False,
        "intraday_high": 0.0,
        "pre_tp_t1_warned": False,
        "guard_ignored_logged": False,
        "closing_nocancel_logged": False,
        "closing_auction_tried": False,
        "closing_unfreeze_done": False,
        "bar5m_last_hhmm": 0,
        "bar5m_was_sealed": False,
        "bar5m_reopen_cnt": 0,
        "bar5m_vwap_streak": 0,
        "trail20_armed": False,
        "dt_defer_logged": False,
        "handled_oids": {},
        "sell_trigger_ts": 0,
        "sell_rung_idx": 0,
        "sell_init_level": "",
        "sell_is_urgent": False,
        "sell_hard_floor_used": False,
        "sell_trigger_ref_px": 0.0,
        "sell_open_wait_logged": False,
        "uptrend_base_bid1": 0.0,
        "uptrend_last_bid1": 0.0,
        "uptrend_last_sample_ts": 0,
        "uptrend_holding": False,
        "uptrend_hold_logged": False,
        "linked_bo_armed": False,
        "linked_bo_expired_logged": False,
        "bo_hb_last_ts": 0,
        "guard_hb_last_ts": 0,
        "guard_hb_last_state": "",
        "restart_backfilled": False,
        "ex_div_warned": False,
        "slippage_checked": False,
    }


def _new_global_state():
    return {
        "initialized": False,
        "date": "",
        "start_hhmmss": 0,
        "config_blocked": False,
        "config_errors": [],
        "date_warned": False,
        "idle_window_logged": False,
        "acct_mismatch_warned": False,
        "wait_cash_logged": False,
        "wait_swap_logged": False,
        "linked_bo_wait_logged": False,
        "linked_bo_rolling_logged": False,
        "overlap_warned": False,
        "swap_cash_wait_logged": False,
        "swap_offline_warned": False,
        "init_avail_cash": 0.0,
        "init_prior_sold_amt": 0.0,
        "swap_saw_old_pos": False,
        "swap_old_est_proceeds": 0.0,
        "swap_cleared_ts": 0,
        "swap_zero_streak": 0,
        "swap_prior_sold_today": False,
        "swap_peak_pos": {},
        "swap_base_sold_vol": {},
        "swap_base_sold_amt": {},
        "init_prior_bought_amt": 0.0,
        "init_live_buy_commit": 0.0,
        "basket_roll_last_avail": -1.0,
        "basket_roll_last_sold_tot": -1.0,
        "basket_pending_avail_drop": 0.0,
        "stale_tick_warned": {},
        "last_clock_drift_chk_ts": 0.0,
        "clock_drift_sec": None,
        "inflight_order": None,
        "in_dispatch": False,
        "pending_fast_dispatch": "",
        "last_avail_cash": 0.0,
        "basket_total_budget": 0.0,
        "basket_ref_avail": 0.0,
        "basket_wave_ref_avail": 0.0,
        "basket_opaque_ext_frozen": 0.0,
        "basket_frz_ref_base": 0.0,
        "basket_frz_ref_pi": 0.0,
        "basket_last_other_ord_frz": 0.0,
        "basket_last_frozen_q": None,
        "basket_last_known_base": 0.0,
        "basket_observed_fee_rate": None,
        "basket_broker_holds_pi": None,
        "basket_opaque_shrink_ticks": 0,
        "basket_opaque_shrink_dt": None,
        "basket_opaque_shrink_max_rem": 0.0,
        "basket_frz_ref_base_map": {},
        "basket_frz_catchup_c6s": set(),
        "basket_pi_false_streak": 0,
        "basket_last_new_pi": 0.0,
        "buy_single": _new_buy_slot(),
        "buy_basket": {},
        "sell_single": _new_sell_slot(),
        "auto_json_tail_loaded": False,
        "auto_json_tail_mtime": 0.0,
        "auto_json_tail_skip_sig": "",
        "sell_basket": {},
        "auto_json_resolved": False,
        "auto_json_loaded": False,
        "auto_json_buy_loaded": False,
        "auto_json_signal_id": "",
        "auto_json_last_rej_key": "",
        "auto_json_wait_logged": False,
        "auto_json_pre0925_logged": False,
        "auto_json_pre0930_logged": False,
        "auto_json_stale_open_logged": False,
        "auto_json_manual_buy": False,
        "auto_json_manual_sell": False,
        "native_tail_d4b_done": False,
        "native_tail_d4b_last_log_key": "",
        "swap_last_ms_ts": None,
    }


_G_STATE = _new_global_state()
_CTX_STATES = {}


def _bind_ctx_state(ContextInfo, st):
    if ContextInfo is not None:
        _CTX_STATES[id(ContextInfo)] = st


def _get_ctx_state(ContextInfo):
    if ContextInfo is not None:
        st = _CTX_STATES.get(id(ContextInfo))
        if st is not None:
            return st
    return _G_STATE


def _safe_float(val, default=0.0):
    if val is None or isinstance(val, bool):
        return default
    try:
        v = float(val)
    except Exception:
        return default
    if not math.isfinite(v):
        return default
    return v


def _safe_pos_float(val, default=0.0):
    v = _safe_float(val, None)
    if v is None or v <= 0.0:
        return default
    return v


def _safe_nonneg_float(val, default=0.0):
    v = _safe_float(val, None)
    if v is None or v < 0.0:
        return default
    return v


def _safe_int(val, default=0):
    if val is None or isinstance(val, bool):
        return default
    try:
        if isinstance(val, int):
            return int(val)
        fv = float(val)
        if not math.isfinite(fv):
            return default
        return int(fv)
    except Exception:
        return default


def _code6(stock_code):
    return str(stock_code or "").split(".")[0]


def _dedup_nonempty_codes(raw_codes, exclude_code=""):
    out = []
    seen = {}
    for c in (raw_codes or []):
        if c and c != exclude_code and (c not in seen):
            out.append(c)
            seen[c] = True
    return out


def _is_buy_slot_busy(slot):
    return bool(slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"])


def _is_buy_slot_committed(slot):
    return bool((slot["sent"] or slot["chase_pending"] or slot["chase_mode"] or slot["done"]) and (not slot["canceled"]))


def _get_all_sell_codes():
    base = [SELL_CODE] if SELL_CODE else []
    return _dedup_nonempty_codes(base + list(SELL_BASKET or []))


def _get_sell_c6_set():
    s = set()
    for c in _get_all_sell_codes():
        c6 = _code6(c)
        if c6:
            s.add(c6)
    return s


def _has_swap_config():
    return (BUY_MODE != "NONE") and (len(_get_all_sell_codes()) > 0)


def _get_sell_slot(code, is_basket=False):
    if not is_basket:
        return _G_STATE["sell_single"]
    if code not in _G_STATE["sell_basket"]:
        _G_STATE["sell_basket"][code] = _new_sell_slot()
    return _G_STATE["sell_basket"][code]


def _get_buy_slot(code, is_basket=False):
    if not is_basket:
        return _G_STATE["buy_single"]
    if code not in _G_STATE["buy_basket"]:
        _G_STATE["buy_basket"][code] = _new_buy_slot()
    return _G_STATE["buy_basket"][code]


def _resolve_buy_cancel_hhmm():
    if BUY_CANCEL_HHMM and int(BUY_CANCEL_HHMM) > 0:
        return int(BUY_CANCEL_HHMM)
    if BUY_STRATEGY in ("s_1to2", "s_high"):
        return 1130
    if BUY_STRATEGY == "s_3to4":
        return 1030
    if BUY_MODE == "BASKET" or BUY_STRATEGY == "s_fangong":
        return 1455
    if BUY_MODE == "TAIL_DIRECT" or BUY_STRATEGY == "s_duli_4b":
        return 1500
    return 1030


def _has_pending_buy_task():
    if BUY_MODE == "NONE":
        return False
    if BUY_MODE == "BASKET":
        for c in (BUY_BASKET or []):
            if c:
                sl = _get_buy_slot(c, is_basket=True)
                if (not sl["done"]) and (not sl["canceled"]):
                    return True
        return False
    if BUY_CODE:
        sl = _get_buy_slot(BUY_CODE, is_basket=False)
        return (not sl["done"]) and (not sl["canceled"])
    return False


def _effective_min_cash():
    if BUY_FIXED_SHARES > 0:
        return 0.0
    if BUY_MAX_CASH > 0.0:
        return min(BUY_MIN_CASH, BUY_MAX_CASH * 0.5)
    return BUY_MIN_CASH


def _validate_stock_code(code, field_name):
    if not isinstance(code, str):
        return "{0} 必须为字符串, 当前={1}".format(field_name, repr(code))
    if code != code.strip():
        return "{0}='{1}' 含首尾多余空格, 请清理".format(field_name, code)
    if not code:
        return None
    if "." not in code:
        hint = ".SH" if code.startswith("6") else ".SZ"
        return "{0}='{1}' 缺少交易所后缀, 请补全为 '{1}{2}'".format(field_name, code, hint)
    parts = code.split(".")
    if len(parts) != 2 or len(parts[0]) != 6 or (not parts[0].isdigit()):
        return "{0}='{1}' 格式非法(须为6位数字+.SH或.SZ)".format(field_name, code)
    c6, suf = parts[0], parts[1]
    if suf in ("sh", "sz", "bj", "SH", "SZ", "BJ") and suf != suf.upper():
        return "{0}='{1}' 后缀必须为大写 '{2}.{3}'".format(field_name, code, c6, suf.upper())
    if suf == "BJ":
        return "{0}='{1}' 为北交所标的, V23策略严禁买入".format(field_name, code)
    if suf not in ("SH", "SZ"):
        return "{0}='{1}' 后缀非法(仅支持 .SH / .SZ)".format(field_name, code)
    if c6.startswith("6") and suf != "SH":
        return "{0}='{1}' 交易所后缀错误, 6开头沪市/科创板必须为 '{2}.SH'".format(field_name, code, c6)
    if c6.startswith(("0", "3")) and suf != "SZ":
        return "{0}='{1}' 交易所后缀错误, 0/3开头深市/创业板必须为 '{2}.SZ'".format(field_name, code, c6)
    if not c6.startswith(("0", "3", "6")):
        return "{0}='{1}' 非A股主板/创业板/科创板代码(须以0/3/6开头)".format(field_name, code)
    return None


def _is_valid_hhmm_or_zero(val):
    if (not isinstance(val, int)) or isinstance(val, bool):
        return False
    if val == 0:
        return True
    if val < 930 or val > 1500:
        return False
    return (val % 100) < 60


def _validate_config():
    """R3 防手误护栏: 启动时拦截互斥冲突/代码拼写/策略名拼错/账号错误"""
    errs = []
    warns = []

    if not isinstance(DRY_RUN, bool):
        errs.append("DRY_RUN 必须为布尔值 True 或 False, 当前={0}".format(repr(DRY_RUN)))

    acct = str(ACCOUNT_ID or "").strip() if isinstance(ACCOUNT_ID, str) else ""
    if acct == "23270291":
        errs.append("ACCOUNT_ID='23270291' 是客户号而非资金账号! 请改回普通资金账号 '18890995'")
    elif (not acct) or (not acct.isdigit()):
        errs.append("ACCOUNT_ID={0} 非法, 请填普通股票资金账号 '18890995'".format(repr(ACCOUNT_ID)))

    if (not isinstance(TRADE_DATE, str)) or len(TRADE_DATE) != 10 or TRADE_DATE[4] != "-" or TRADE_DATE[7] != "-":
        errs.append("TRADE_DATE={0} 格式非法(必须为 YYYY-MM-DD)".format(repr(TRADE_DATE)))
    elif not (TRADE_DATE[:4].isdigit() and TRADE_DATE[5:7].isdigit() and TRADE_DATE[8:10].isdigit()):
        errs.append("TRADE_DATE={0} 含非数字日期".format(repr(TRADE_DATE)))

    for nm, val, valid_set, err_fmt in (
        ("BUY_MODE", BUY_MODE, _VALID_BUY_MODES, "BUY_MODE={0} 非法, 仅允许 {1}"),
        ("BUY_STRATEGY", BUY_STRATEGY, _VALID_BUY_STRATEGIES, "BUY_STRATEGY={0} 非法或已退役, 仅允许 {1}"),
        ("SELL_STRATEGY", SELL_STRATEGY, _VALID_SELL_STRATEGIES, "SELL_STRATEGY={0} 拼写错误, 仅允许 {1}"),
        ("SELL_1455_MODE", SELL_1455_MODE, _VALID_1455_MODES, "SELL_1455_MODE={0} 非法, 仅允许 {1}"),
        ("SELL_1455_YANG_SUBMODE", SELL_1455_YANG_SUBMODE, _VALID_YANG_SUBMODES, "SELL_1455_YANG_SUBMODE={0} 非法, 仅允许 {1}"),
        ("SELL_BASKET_MODE", SELL_BASKET_MODE, _VALID_SELL_BASKET_MODES, "SELL_BASKET_MODE={0} 非法, 仅允许 {1}"),
        ("SELL_OPEN_INIT_LEVEL", SELL_OPEN_INIT_LEVEL, _VALID_SELL_INIT_LEVELS, "SELL_OPEN_INIT_LEVEL={0} 非法, 仅允许 {1}"),
    ):
        if val not in valid_set:
            errs.append(err_fmt.format(repr(val), valid_set))

    if not _is_valid_hhmm_or_zero(BUY_CANCEL_HHMM):
        errs.append("BUY_CANCEL_HHMM={0} 非法(须为0或4位交易时间如1030/1130, 勿填6位如113000)".format(repr(BUY_CANCEL_HHMM)))
    if not _is_valid_hhmm_or_zero(SELL_GUARD_START_HHMM):
        errs.append("SELL_GUARD_START_HHMM={0} 非法(须为0或4位交易时间如1345, 勿填6位如134500)".format(repr(SELL_GUARD_START_HHMM)))
    for hnm, hval in (
        ("SELL_3TO4_REOPEN_START_HHMM", SELL_3TO4_REOPEN_START_HHMM),
        ("SELL_20CM_TRAIL_START_HHMM", SELL_20CM_TRAIL_START_HHMM),
        ("SELL_2TO3_UNSEAL_HHMM", SELL_2TO3_UNSEAL_HHMM),
        ("SELL_2TO3_PM_HHMM", SELL_2TO3_PM_HHMM),
    ):
        if not _is_valid_hhmm_or_zero(hval):
            errs.append("{0}={1} 非法(须为0或4位交易时间如1000/1315/1030/1330)".format(hnm, repr(hval)))

    if not isinstance(BUY_BASKET, (list, tuple)):
        errs.append("BUY_BASKET 必须为列表 list")
        buy_basket_list = []
    else:
        buy_basket_list = [c for c in BUY_BASKET if c != ""]

    if not isinstance(SELL_BASKET, (list, tuple)):
        errs.append("SELL_BASKET 必须为列表 list")
        sell_basket_list = []
    else:
        sell_basket_list = [c for c in SELL_BASKET if c != ""]

    has_buy_code = bool(BUY_CODE)
    has_buy_basket = len(buy_basket_list) > 0
    has_sell_code = bool(SELL_CODE)
    has_sell_basket = len(sell_basket_list) > 0

    if has_buy_code and has_buy_basket:
        errs.append("参数互斥拦截: 不能同时填写 BUY_CODE({0}) 与 BUY_BASKET({1}), 请清空其一!".format(
            BUY_CODE, buy_basket_list))
    if has_sell_code and has_sell_basket:
        errs.append("参数互斥拦截: 不能同时填写 SELL_CODE({0}) 与 SELL_BASKET({1}), 请清空其一!".format(
            SELL_CODE, sell_basket_list))

    if BUY_MODE in ("OPEN_DIRECT", "BREAKOUT", "TAIL_DIRECT") and (not has_buy_code):
        errs.append("BUY_MODE={0} 但 BUY_CODE 为空, 请填买入代码或改 BUY_MODE='NONE'".format(BUY_MODE))
    if BUY_MODE == "TAIL_DIRECT" and BUY_STRATEGY != "s_duli_4b":
        errs.append("BUY_MODE='TAIL_DIRECT' 仅允许 BUY_STRATEGY='s_duli_4b', 当前={0}".format(repr(BUY_STRATEGY)))
    if BUY_MODE == "BASKET" and (not has_buy_basket):
        errs.append("BUY_MODE='BASKET' 但 BUY_BASKET 为空, 请填篮子代码列表")
    if BUY_MODE == "NONE" and (has_buy_code or has_buy_basket):
        warns.append("WARN BUY_MODE='NONE' 但仍残留 BUY_CODE/BUY_BASKET, 本次不会执行买入! 如需买入请改 BUY_MODE")

    if has_buy_code:
        ce = _validate_stock_code(BUY_CODE, "BUY_CODE")
        if ce:
            errs.append(ce)
    if has_sell_code:
        ce = _validate_stock_code(SELL_CODE, "SELL_CODE")
        if ce:
            errs.append(ce)
    for idx, bc in enumerate(buy_basket_list):
        ce = _validate_stock_code(bc, "BUY_BASKET[{0}]".format(idx))
        if ce:
            errs.append(ce)
    for idx, sc in enumerate(sell_basket_list):
        ce = _validate_stock_code(sc, "SELL_BASKET[{0}]".format(idx))
        if ce:
            errs.append(ce)
    for ref_nm, ref_val in (("BUY_BASKET_REF", BUY_BASKET_REF), ("SELL_BASKET_REF", SELL_BASKET_REF)):
        if not isinstance(ref_val, dict):
            errs.append("{0} 必须为字典 dict".format(ref_nm))
        else:
            for k in ref_val.keys():
                ce = _validate_stock_code(k, "{0}键".format(ref_nm))
                if ce:
                    errs.append(ce)

    for bnm, bval in (
        ("BUY_OPEN_PRE_BURY", BUY_OPEN_PRE_BURY),
        ("BUY_SWAP_INCREMENTAL", BUY_SWAP_INCREMENTAL),
        ("BUY_BREAKOUT_CHASE_ONCE", BUY_BREAKOUT_CHASE_ONCE),
        ("SELL_1030_VWAP_CUT", SELL_1030_VWAP_CUT),
        ("SELL_1430_ZHA_BAN_RUN", SELL_1430_ZHA_BAN_RUN),
        ("SELL_1430_REQUIRE_1030_ZT", SELL_1430_REQUIRE_1030_ZT),
        ("SELL_V232_3TO4_ENABLED", SELL_V232_3TO4_ENABLED),
        ("SELL_V232_20CM_ENABLED", SELL_V232_20CM_ENABLED),
        ("SELL_V232_DULI_20CM_ENABLED", SELL_V232_DULI_20CM_ENABLED),
        ("SELL_V232_2TO3_ENABLED", SELL_V232_2TO3_ENABLED),
        ("SELL_2TO3_BUY_DAY_SEALED", SELL_2TO3_BUY_DAY_SEALED),
    ):
        if not isinstance(bval, bool):
            errs.append("{0}={1} 必须为布尔值 True 或 False".format(bnm, repr(bval)))

    if (not isinstance(BUY_CASH_RATIO, (int, float))) or isinstance(BUY_CASH_RATIO, bool):
        errs.append("BUY_CASH_RATIO={0} 必须为数字".format(repr(BUY_CASH_RATIO)))
    else:
        cr = _safe_float(BUY_CASH_RATIO, -1.0)
        if cr <= 0.0 or cr > 1.0:
            errs.append("BUY_CASH_RATIO={0} 必须在 (0, 1.0] 之间".format(repr(BUY_CASH_RATIO)))
    if (not isinstance(BUY_FIXED_SHARES, int)) or isinstance(BUY_FIXED_SHARES, bool) or BUY_FIXED_SHARES < 0:
        errs.append("BUY_FIXED_SHARES={0} 必须为非负整数".format(repr(BUY_FIXED_SHARES)))
    if (not isinstance(SELL_3TO4_RISK7_CNT, int)) or isinstance(SELL_3TO4_RISK7_CNT, bool) or SELL_3TO4_RISK7_CNT < 0:
        errs.append("SELL_3TO4_RISK7_CNT={0} 必须为非负整数".format(repr(SELL_3TO4_RISK7_CNT)))
    if (not isinstance(SELL_OPEN_DELAY_SEC, int)) or isinstance(SELL_OPEN_DELAY_SEC, bool) or SELL_OPEN_DELAY_SEC < 0 or SELL_OPEN_DELAY_SEC > 180:
        errs.append("SELL_OPEN_DELAY_SEC={0} 必须为 [0, 180] 整数秒".format(repr(SELL_OPEN_DELAY_SEC)))
    if (not isinstance(SELL_OPEN_UPTREND_MAX_SEC, int)) or isinstance(SELL_OPEN_UPTREND_MAX_SEC, bool) or SELL_OPEN_UPTREND_MAX_SEC < 0 or SELL_OPEN_UPTREND_MAX_SEC > 180:
        errs.append("SELL_OPEN_UPTREND_MAX_SEC={0} 必须为 [0, 180] 整数秒".format(repr(SELL_OPEN_UPTREND_MAX_SEC)))
    elif SELL_OPEN_UPTREND_MAX_SEC > 0 and isinstance(SELL_OPEN_DELAY_SEC, int) and (not isinstance(SELL_OPEN_DELAY_SEC, bool)) and SELL_OPEN_UPTREND_MAX_SEC < SELL_OPEN_DELAY_SEC:
        errs.append("SELL_OPEN_UPTREND_MAX_SEC={0} 开启时不得小于 SELL_OPEN_DELAY_SEC={1}".format(SELL_OPEN_UPTREND_MAX_SEC, SELL_OPEN_DELAY_SEC))
    elif SELL_OPEN_UPTREND_MAX_SEC > 0 and str(SELL_OPEN_INIT_LEVEL or "").strip().lower() == "prebury":
        errs.append("SELL_OPEN_INIT_LEVEL='prebury' 时禁止开启 SELL_OPEN_UPTREND_MAX_SEC={0}".format(SELL_OPEN_UPTREND_MAX_SEC))
    if (not isinstance(SELL_CHASE_STEP_SEC, int)) or isinstance(SELL_CHASE_STEP_SEC, bool) or SELL_CHASE_STEP_SEC < 2 or SELL_CHASE_STEP_SEC > 60:
        errs.append("SELL_CHASE_STEP_SEC={0} 必须为 [2, 60] 整数秒".format(repr(SELL_CHASE_STEP_SEC)))
    if (not isinstance(SELL_HARD_FLOOR_SEC, int)) or isinstance(SELL_HARD_FLOOR_SEC, bool) or SELL_HARD_FLOOR_SEC < 0 or SELL_HARD_FLOOR_SEC > 300:
        errs.append("SELL_HARD_FLOOR_SEC={0} 必须为 [0, 300] 整数秒".format(repr(SELL_HARD_FLOOR_SEC)))
    if (not isinstance(SELL_LINKED_BO_WARN_PCT, (int, float))) or isinstance(SELL_LINKED_BO_WARN_PCT, bool):
        errs.append("SELL_LINKED_BO_WARN_PCT={0} 必须为数值".format(repr(SELL_LINKED_BO_WARN_PCT)))
    else:
        lb_fv = _safe_float(SELL_LINKED_BO_WARN_PCT, -999.0)
        if lb_fv < -1.0 or (lb_fv < 0.0 and abs(lb_fv + 1.0) > 1e-6) or lb_fv > 10.0:
            errs.append("SELL_LINKED_BO_WARN_PCT={0} 必须为 -1.0(关闭) 或 [0.0, 10.0]".format(repr(SELL_LINKED_BO_WARN_PCT)))
    for inm, ival in (
        ("SELL_3TO4_REOPEN_CNT_MIN", SELL_3TO4_REOPEN_CNT_MIN),
        ("SELL_2TO3_HOLD_DAY", SELL_2TO3_HOLD_DAY),
        ("SELL_2TO3_UNSEAL_BARS", SELL_2TO3_UNSEAL_BARS),
        ("SELL_2TO3_PM_BARS", SELL_2TO3_PM_BARS),
    ):
        if (not isinstance(ival, int)) or isinstance(ival, bool) or ival < 1:
            errs.append("{0}={1} 必须为正整数 >= 1".format(inm, repr(ival)))
    for nm, val in (
        ("BUY_MIN_CASH", BUY_MIN_CASH),
        ("BUY_MAX_CASH", BUY_MAX_CASH),
        ("BUY_SWAP_MIN_SLICE_CASH", BUY_SWAP_MIN_SLICE_CASH),
        ("BUY_TRIGGER_PX", BUY_TRIGGER_PX),
        ("BUY_LIMIT_PX", BUY_LIMIT_PX),
        ("BUY_OPEN_REF_PX", BUY_OPEN_REF_PX),
        ("BUY_OPEN_MAX_CHASE_PCT", BUY_OPEN_MAX_CHASE_PCT),
        ("BUY_BASKET_MAX_CHASE_PCT", BUY_BASKET_MAX_CHASE_PCT),
        ("SELL_PRE_CLOSE", SELL_PRE_CLOSE),
        ("SELL_ZT_PX", SELL_ZT_PX),
        ("SELL_0925_CUT_BELOW", SELL_0925_CUT_BELOW),
        ("SELL_0925_TP_ABOVE", SELL_0925_TP_ABOVE),
        ("SELL_PRE_LIMIT_TP_PX", SELL_PRE_LIMIT_TP_PX),
        ("SELL_GUARD_ACTIVATE_PCT", SELL_GUARD_ACTIVATE_PCT),
        ("SELL_GUARD_FLOOR_PCT", SELL_GUARD_FLOOR_PCT),
        ("SELL_1455_YANG_MIN_PCT", SELL_1455_YANG_MIN_PCT),
        ("SELL_20CM_TRAIL_ARM_PCT", SELL_20CM_TRAIL_ARM_PCT),
        ("SELL_20CM_TRAIL_DD_PP", SELL_20CM_TRAIL_DD_PP),
    ):
        if (not isinstance(val, (int, float))) or isinstance(val, bool):
            errs.append("{0}={1} 必须为数值(勿写字符串或None)".format(nm, repr(val)))
            continue
        fv = _safe_float(val, -1.0)
        if fv < 0.0:
            errs.append("{0}={1} 不能为负数或非有限数值".format(nm, repr(val)))
    if (not isinstance(SELL_2TO3_PM_MAX_PCT, (int, float))) or isinstance(SELL_2TO3_PM_MAX_PCT, bool):
        errs.append("SELL_2TO3_PM_MAX_PCT={0} 必须为数值".format(repr(SELL_2TO3_PM_MAX_PCT)))
    else:
        pm_fv = _safe_float(SELL_2TO3_PM_MAX_PCT, None)
        if pm_fv is None or pm_fv < -20.0 or pm_fv > 20.0:
            errs.append("SELL_2TO3_PM_MAX_PCT={0} 必须在 [-20.0, 20.0] 之间".format(repr(SELL_2TO3_PM_MAX_PCT)))

    if not isinstance(TAIL_D4B_PARK_SWAP, bool):
        errs.append("TAIL_D4B_PARK_SWAP={0} 必须为布尔值 True 或 False".format(repr(TAIL_D4B_PARK_SWAP)))
    if (not isinstance(TAIL_D4B_REAL_TURN_MIN, (int, float))) or isinstance(TAIL_D4B_REAL_TURN_MIN, bool):
        errs.append("TAIL_D4B_REAL_TURN_MIN={0} 必须为数值".format(repr(TAIL_D4B_REAL_TURN_MIN)))
    else:
        rtm_fv = _safe_float(TAIL_D4B_REAL_TURN_MIN, -1.0)
        if rtm_fv < 0.0 or rtm_fv > 500.0:
            errs.append("TAIL_D4B_REAL_TURN_MIN={0} 必须在 [0.0, 500.0] 之间".format(repr(TAIL_D4B_REAL_TURN_MIN)))
    if not isinstance(TAIL_D4B_CANDS, (list, tuple)):
        errs.append("TAIL_D4B_CANDS 必须为列表或元组")
    else:
        for idx, item in enumerate(TAIL_D4B_CANDS):
            if (not isinstance(item, (list, tuple))) or len(item) != 3:
                errs.append("TAIL_D4B_CANDS[{0}] 必须为3元组 (qcode, prev_close, real_free_mcap_yi)".format(idx))
                continue
            ce_t = _validate_stock_code(item[0], "TAIL_D4B_CANDS[{0}][0]".format(idx))
            if ce_t:
                errs.append(ce_t)
            elif not item[0]:
                errs.append("TAIL_D4B_CANDS[{0}][0] 不能为空".format(idx))
            pc_t = _safe_pos_float(item[1], 0.0)
            rf_t = _safe_pos_float(item[2], 0.0)
            if isinstance(item[1], bool) or pc_t <= 0.0:
                errs.append("TAIL_D4B_CANDS[{0}][1] prev_close必须>0".format(idx))
            if isinstance(item[2], bool) or rf_t <= 0.0:
                errs.append("TAIL_D4B_CANDS[{0}][2] real_free_mcap_yi必须>0".format(idx))

    if BUY_MODE == "BASKET" and _safe_int(BUY_FIXED_SHARES, 0) > 0:
        warns.append("WARN BUY_MODE='BASKET' 忽略 BUY_FIXED_SHARES={0}, 改按资金1/N等权分配".format(BUY_FIXED_SHARES))
    if _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0 and _safe_nonneg_float(SELL_0925_CUT_BELOW, 0.0) >= 9000.0:
        warns.append("WARN 同时配置了 SELL_LINKED_BO_WARN_PCT>=0 与 SELL_0925_CUT_BELOW>=9000, 早盘强清将优先生效!")

    return (errs, warns)

# --- [01b_v25_autojson.py] ---
BRIDGE_DIR = r"C:\qmt_state"
AUTO_JSON_STATE_PATH = ""

SYSTEM_VERSION = "S4.0"
DISPLAY_VERSION = "S4.2"
ACCEPTED_SOURCE_VERSIONS = (
    "V23.2_Full", "V25.0", "V25.0_Full", "V25.1", "V25.1_Full", "V25.2", "V25.2_Full", "V25.3", "V25.3_Full", "V25.4", "V25.4_Full",
    "S4", "S4.0", "S4.0_Full", "S4.1", "S4.1_Full", "S4.2", "S4.2_Full", "S6.0", "S6.0_Full", "S6.1", "S6.1_Full", "S6.2", "S6.2_Full",
)
_V25_SCHEMA = "v25_daily_order_signal_v1"

_V25_BUY_FLOAT_KEYS = (
    "BUY_TRIGGER_PX", "BUY_LIMIT_PX", "BUY_OPEN_REF_PX", "BUY_OPEN_MAX_CHASE_PCT",
    "BUY_CASH_RATIO", "BUY_MIN_CASH", "BUY_MAX_CASH", "BUY_BASKET_MAX_CHASE_PCT",
    "BUY_SWAP_MIN_SLICE_CASH",
)
_V25_BUY_INT_KEYS = ("BUY_CANCEL_HHMM", "BUY_FIXED_SHARES")
_V25_BUY_BOOL_KEYS = ("BUY_OPEN_PRE_BURY", "BUY_SWAP_INCREMENTAL", "BUY_BREAKOUT_CHASE_ONCE")
_V25_BUY_STR_KEYS = ("BUY_MODE", "BUY_STRATEGY", "BUY_CODE")

_V25_SELL_FLOAT_KEYS = (
    "SELL_PRE_CLOSE", "SELL_ZT_PX", "SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE",
    "SELL_PRE_LIMIT_TP_PX", "SELL_GUARD_ACTIVATE_PCT", "SELL_GUARD_FLOOR_PCT",
    "SELL_1455_YANG_MIN_PCT", "SELL_20CM_TRAIL_ARM_PCT", "SELL_20CM_TRAIL_DD_PP",
    "SELL_2TO3_PM_MAX_PCT", "SELL_LINKED_BO_WARN_PCT",
)
_V25_SELL_INT_KEYS = (
    "SELL_GUARD_START_HHMM", "SELL_3TO4_RISK7_CNT", "SELL_3TO4_REOPEN_START_HHMM",
    "SELL_3TO4_REOPEN_CNT_MIN", "SELL_20CM_TRAIL_START_HHMM", "SELL_2TO3_HOLD_DAY",
    "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_UNSEAL_BARS", "SELL_2TO3_PM_HHMM", "SELL_2TO3_PM_BARS",
    "SELL_OPEN_DELAY_SEC", "SELL_OPEN_UPTREND_MAX_SEC", "SELL_CHASE_STEP_SEC", "SELL_HARD_FLOOR_SEC",
)
_V25_SELL_BOOL_KEYS = (
    "SELL_1030_VWAP_CUT", "SELL_1430_ZHA_BAN_RUN", "SELL_1430_REQUIRE_1030_ZT",
    "SELL_V232_3TO4_ENABLED", "SELL_V232_20CM_ENABLED", "SELL_V232_DULI_20CM_ENABLED", "SELL_V232_2TO3_ENABLED",
    "SELL_2TO3_BUY_DAY_SEALED",
)
_V25_SELL_STR_KEYS = (
    "SELL_CODE", "SELL_STRATEGY", "SELL_1455_MODE", "SELL_1455_YANG_SUBMODE",
    "SELL_BASKET_MODE", "SELL_OPEN_INIT_LEVEL",
)


def _v25_state_candidates():
    if AUTO_JSON_STATE_PATH:
        return [AUTO_JSON_STATE_PATH]
    if os.name == "nt":
        return [
            r"C:\qmt_state\v25_consumed_signals.json",
            os.path.join(os.path.expanduser(chr(126)), "v25_consumed_signals.json"),
        ]
    return [os.path.join(os.path.expanduser(chr(126)), ".v25_qmt_consumed_signals.json")]


def _v25_read_json_tolerant(path):
    try:
        with open(path, "rb") as f:
            raw_b = f.read()
        raw = raw_b.decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return (None, "empty_file")
        obj, _ = json.JSONDecoder().raw_decode(raw)
        if not isinstance(obj, dict):
            return (None, "json_root_not_dict")
        return (obj, None)
    except Exception as e:
        return (None, str(e))


def _v25_load_consumed_map():
    merged = {}
    for p in _v25_state_candidates():
        if not p or (not os.path.exists(p)):
            continue
        obj, _err = _v25_read_json_tolerant(p)
        if isinstance(obj, dict) and isinstance(obj.get("consumed"), dict):
            merged.update(obj["consumed"])
    return merged


def _v25_signal_key(sig_id, is_dry):
    return "{0}:{1}".format("DRY" if is_dry else "LIVE", str(sig_id or "").strip())


def _v25_is_signal_consumed(sig_id, is_dry):
    key = _v25_signal_key(sig_id, is_dry)
    consumed = _v25_load_consumed_map()
    return key in consumed


def _v25_mark_signal_consumed(sig_id, trade_date, is_dry, buy_desc):
    consumed = _v25_load_consumed_map()
    key = _v25_signal_key(sig_id, is_dry)
    consumed[key] = {
        "signal_id": str(sig_id or ""),
        "trade_date": str(trade_date or ""),
        "mode": "DRY" if is_dry else "LIVE",
        "buy": str(buy_desc or ""),
        "consumed_at": _now_str(),
    }
    if len(consumed) > 60:
        items = sorted(consumed.items(), key=lambda kv: str((kv[1] or {}).get("consumed_at", "")))
        consumed = dict(items[-60:])
    state_obj = {
        "schema": "v25_consumed_signals_v1",
        "updated_at": _now_str(),
        "consumed": consumed,
    }
    raw_bytes = (json.dumps(state_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for p in _v25_state_candidates():
        if not p:
            continue
        try:
            parent = os.path.dirname(p)
            if parent and (not os.path.exists(parent)):
                os.makedirs(parent, exist_ok=True)
            tmp_p = p + ".tmp"
            with open(tmp_p, "wb") as f:
                f.write(raw_bytes)
            os.replace(tmp_p, p)
            return True
        except Exception:
            try:
                with open(p, "wb") as f:
                    f.write(raw_bytes)
                return True
            except Exception:
                continue
    return False


def _v25_parse_gen_cst(gen_str, today_str):
    if not isinstance(gen_str, str):
        return (False, 0)
    s = gen_str.strip()
    if len(s) < 19:
        return (False, 0)
    if s[4] != "-" or s[7] != "-" or (s[10] not in (" ", "T")) or s[13] != ":" or s[16] != ":":
        return (False, 0)
    if s[:10] != today_str:
        return (False, 0)
    hh_s, mm_s, ss_s = s[11:13], s[14:16], s[17:19]
    if not (hh_s.isdigit() and mm_s.isdigit() and ss_s.isdigit()):
        return (False, 0)
    hh, mm, ss = int(hh_s), int(mm_s), int(ss_s)
    if not (0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59):
        return (False, 0)
    hms = hh * 10000 + mm * 100 + ss
    if hms < 92500:
        return (False, hms)
    return (True, hms)


def _v25_is_num(val):
    if isinstance(val, bool) or (not isinstance(val, (int, float))):
        return False
    return _safe_float(val, None) is not None


def _v25_is_int_strict(val):
    return isinstance(val, int) and (not isinstance(val, bool))


def _v25_validate_json_payload(payload, today_str, check_buy=True, check_sell=True):
    if not isinstance(payload, dict):
        return (False, "NOT_DICT", "[AUTO_JSON] 铁锁5校验失败: JSON根节点不是字典")
    if str(payload.get("schema") or "") != _V25_SCHEMA:
        return (False, "BAD_SCHEMA", "[AUTO_JSON] 铁锁5校验失败: schema={0} != {1}".format(
            repr(payload.get("schema")), _V25_SCHEMA))
    td = str(payload.get("trade_date") or "").strip()
    if td != today_str:
        return (False, "DATE_MISMATCH", "[AUTO_JSON] 铁锁1拒读隔日JSON: trade_date={0} != 当日={1}".format(
            td or "空", today_str))
    gen_raw = payload.get("generated_at_cst")
    ok_ts, gen_hms = _v25_parse_gen_cst(gen_raw, today_str)
    if not ok_ts:
        return (False, "TS_TOO_EARLY", "[AUTO_JSON] 铁锁2拒读过早/无效时间戳JSON: generated_at_cst={0} (须当日>=09:25:00)".format(
            repr(gen_raw)))
    sig_id = str(payload.get("signal_id") or "").strip()
    if not sig_id:
        return (False, "NO_SIGNAL_ID", "[AUTO_JSON] 铁锁5校验失败: 缺少 signal_id")
    src_ver = str(payload.get("source_version") or "").strip()
    if src_ver and src_ver not in ACCEPTED_SOURCE_VERSIONS:
        return (False, "BAD_SOURCE_VER", "[AUTO_JSON] 铁锁5校验失败: source_version={0} 不支持".format(repr(src_ver)))
    sys_ver = str(payload.get("system_version") or "").strip()
    if sys_ver and sys_ver not in ACCEPTED_SOURCE_VERSIONS:
        return (False, "BAD_SYS_VER", "[AUTO_JSON] 铁锁5校验失败: system_version={0} 不支持".format(repr(sys_ver)))
    acct = str(payload.get("account_id") or "").strip()
    if acct and acct != str(ACCOUNT_ID or "").strip():
        return (False, "ACCT_MISMATCH", "[AUTO_JSON] 铁锁5校验失败: account_id={0} != {1}".format(acct, ACCOUNT_ID))

    buy_cfg = payload.get("buy")
    if not isinstance(buy_cfg, dict):
        return (False, "BUY_NOT_DICT", "[AUTO_JSON] 铁锁5校验失败: 缺少 buy 字典")
    sell_cfg = payload.get("sell")
    if sell_cfg is None:
        sell_cfg = {}
    if not isinstance(sell_cfg, dict):
        return (False, "SELL_NOT_DICT", "[AUTO_JSON] 铁锁5校验失败: sell 必须为字典")

    if check_buy:
        b_mode = buy_cfg.get("BUY_MODE", "NONE")
        if b_mode not in _VALID_BUY_MODES:
            return (False, "BAD_BUY_MODE", "[AUTO_JSON] 铁锁5校验失败: BUY_MODE={0} 非法".format(repr(b_mode)))
        b_code_val = buy_cfg.get("BUY_CODE", "")
        if b_code_val is None:
            b_code_raw = ""
        elif not isinstance(b_code_val, str):
            return (False, "BAD_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: BUY_CODE 必须为字符串")
        else:
            b_code_raw = b_code_val
            if b_code_raw:
                ce = _validate_stock_code(b_code_raw, "BUY_CODE")
                if ce:
                    return (False, "BAD_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
        b_basket_raw = buy_cfg.get("BUY_BASKET", [])
        b_basket_clean = []
        if b_basket_raw is not None:
            if not isinstance(b_basket_raw, list):
                return (False, "BAD_BASKET", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET 须为列表")
            for bc in b_basket_raw:
                if (not isinstance(bc, str)) or (not bc.strip()):
                    return (False, "BAD_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET 含非字符串或空代码")
                ce = _validate_stock_code(bc, "BUY_BASKET")
                if ce:
                    return (False, "BAD_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                b_basket_clean.append(bc)
        if b_code_raw and b_basket_clean:
            return (False, "BAD_BUY_MUTEX", "[AUTO_JSON] 铁锁5校验失败: BUY_CODE 与 BUY_BASKET 互斥")
        if "BUY_BASKET_REF" in buy_cfg and buy_cfg["BUY_BASKET_REF"] is not None:
            b_ref_chk = buy_cfg["BUY_BASKET_REF"]
            if not isinstance(b_ref_chk, dict):
                return (False, "BAD_BASKET_REF", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET_REF 须为字典")
            for rk in b_ref_chk.keys():
                if (not isinstance(rk, str)) or (not rk.strip()):
                    return (False, "BAD_BASKET_REF_KEY", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET_REF 含空键")
                ce = _validate_stock_code(rk, "BUY_BASKET_REF键")
                if ce:
                    return (False, "BAD_BASKET_REF_KEY", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
        if "BUY_STRATEGY" in buy_cfg or b_mode != "NONE":
            b_strat = buy_cfg.get("BUY_STRATEGY", "s_2to3")
            if b_mode != "NONE":
                if b_strat not in _VALID_BUY_STRATEGIES:
                    return (False, "BAD_BUY_STRAT", "[AUTO_JSON] 铁锁5校验失败: BUY_STRATEGY={0} 非法或已退役".format(repr(b_strat)))
            elif b_strat not in ("", None) and b_strat not in _VALID_BUY_STRATEGIES:
                return (False, "BAD_BUY_STRAT", "[AUTO_JSON] 铁锁5校验失败: BUY_STRATEGY={0} 非法或已退役".format(repr(b_strat)))
        if b_mode != "NONE":
            if b_mode in ("OPEN_DIRECT", "TAIL_DIRECT"):
                b_code = buy_cfg.get("BUY_CODE", "")
                if not b_code:
                    return (False, "EMPTY_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: {0} 缺少 BUY_CODE".format(b_mode))
                ce = _validate_stock_code(b_code, "BUY_CODE")
                if ce:
                    return (False, "BAD_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                if b_mode == "TAIL_DIRECT" and buy_cfg.get("BUY_STRATEGY") != "s_duli_4b":
                    return (False, "BAD_TAIL_STRAT", "[AUTO_JSON] 铁锁5校验失败: TAIL_DIRECT 仅允许 BUY_STRATEGY='s_duli_4b'")
                if (not _v25_is_num(buy_cfg.get("BUY_OPEN_REF_PX"))) or _safe_pos_float(buy_cfg.get("BUY_OPEN_REF_PX"), 0.0) <= 0.0:
                    return (False, "BAD_OPEN_REF", "[AUTO_JSON] 铁锁5校验失败: {0} BUY_OPEN_REF_PX 必须>0".format(b_mode))
                if (not _v25_is_num(buy_cfg.get("BUY_LIMIT_PX"))) or _safe_pos_float(buy_cfg.get("BUY_LIMIT_PX"), 0.0) <= 0.0:
                    return (False, "BAD_LIMIT_PX", "[AUTO_JSON] 铁锁5校验失败: {0} BUY_LIMIT_PX 必须>0".format(b_mode))
            elif b_mode == "BREAKOUT":
                b_code = buy_cfg.get("BUY_CODE", "")
                if not b_code:
                    return (False, "EMPTY_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: BREAKOUT 缺少 BUY_CODE")
                ce = _validate_stock_code(b_code, "BUY_CODE")
                if ce:
                    return (False, "BAD_BUY_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                if (not _v25_is_num(buy_cfg.get("BUY_TRIGGER_PX"))) or _safe_pos_float(buy_cfg.get("BUY_TRIGGER_PX"), 0.0) <= 0.0:
                    return (False, "BAD_TRIG_PX", "[AUTO_JSON] 铁锁5校验失败: BREAKOUT BUY_TRIGGER_PX 必须>0")
                if (not _v25_is_num(buy_cfg.get("BUY_LIMIT_PX"))) or _safe_pos_float(buy_cfg.get("BUY_LIMIT_PX"), 0.0) <= 0.0:
                    return (False, "BAD_LIMIT_PX", "[AUTO_JSON] 铁锁5校验失败: BREAKOUT BUY_LIMIT_PX 必须>0")
                if "BUY_OPEN_REF_PX" in buy_cfg:
                    if (not _v25_is_num(buy_cfg.get("BUY_OPEN_REF_PX"))) or _safe_nonneg_float(buy_cfg.get("BUY_OPEN_REF_PX"), -1.0) < 0.0:
                        return (False, "BAD_OPEN_REF", "[AUTO_JSON] 铁锁5校验失败: BREAKOUT BUY_OPEN_REF_PX 非法")
            elif b_mode == "BASKET":
                b_list = buy_cfg.get("BUY_BASKET")
                b_ref = buy_cfg.get("BUY_BASKET_REF")
                if (not isinstance(b_list, list)) or (not b_basket_clean):
                    return (False, "EMPTY_BASKET", "[AUTO_JSON] 铁锁5校验失败: BASKET 缺少 BUY_BASKET")
                if not isinstance(b_ref, dict):
                    return (False, "BAD_BASKET_REF", "[AUTO_JSON] 铁锁5校验失败: BASKET 缺少 BUY_BASKET_REF")
                for bc in b_basket_clean:
                    ce = _validate_stock_code(bc, "BUY_BASKET")
                    if ce:
                        return (False, "BAD_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                    ri = b_ref.get(bc)
                    if not isinstance(ri, dict):
                        return (False, "MISS_BASKET_REF", "[AUTO_JSON] 铁锁5校验失败: BUY_BASKET_REF 缺 {0}".format(bc))
                    if _safe_pos_float(ri.get("open"), 0.0) <= 0.0:
                        return (False, "BAD_BASKET_OPEN", "[AUTO_JSON] 铁锁5校验失败: {0} open<=0".format(bc))
                    if _safe_pos_float(ri.get("zt"), 0.0) <= 0.0 and _safe_pos_float(ri.get("pre_close"), 0.0) <= 0.0:
                        return (False, "BAD_BASKET_ZT", "[AUTO_JSON] 铁锁5校验失败: {0} 缺有效 zt/pre_close".format(bc))
        for bfk in _V25_BUY_FLOAT_KEYS:
            if bfk in buy_cfg and buy_cfg[bfk] is not None:
                if not _v25_is_num(buy_cfg[bfk]):
                    return (False, "BAD_BUY_NUM", "[AUTO_JSON] 铁锁5校验失败: {0} 须为有限数值".format(bfk))
                fv = _safe_float(buy_cfg[bfk], -1.0)
                if bfk == "BUY_CASH_RATIO":
                    if fv <= 0.0 or fv > 1.0:
                        return (False, "BAD_CASH_RATIO", "[AUTO_JSON] 铁锁5校验失败: BUY_CASH_RATIO 须在 (0, 1]")
                elif fv < 0.0:
                    return (False, "BAD_BUY_NEG", "[AUTO_JSON] 铁锁5校验失败: {0} 不能为负".format(bfk))
        for bik in _V25_BUY_INT_KEYS:
            if bik in buy_cfg and buy_cfg[bik] is not None:
                if (not _v25_is_int_strict(buy_cfg[bik])) or buy_cfg[bik] < 0:
                    return (False, "BAD_BUY_INT", "[AUTO_JSON] 铁锁5校验失败: {0} 须为非负整数".format(bik))
                if bik == "BUY_CANCEL_HHMM" and (not _is_valid_hhmm_or_zero(buy_cfg[bik])):
                    return (False, "BAD_BUY_HHMM", "[AUTO_JSON] 铁锁5校验失败: BUY_CANCEL_HHMM 非法")
        for bbk in _V25_BUY_BOOL_KEYS:
            if bbk in buy_cfg and buy_cfg[bbk] is not None and (not isinstance(buy_cfg[bbk], bool)):
                return (False, "BAD_BUY_BOOL", "[AUTO_JSON] 铁锁5校验失败: {0} 须为布尔值".format(bbk))

    if check_sell:
        s_code_val = sell_cfg.get("SELL_CODE", "")
        if s_code_val is None:
            s_code = ""
        elif not isinstance(s_code_val, str):
            return (False, "BAD_SELL_CODE", "[AUTO_JSON] 铁锁5校验失败: SELL_CODE 必须为字符串")
        else:
            s_code = s_code_val
            if s_code:
                ce = _validate_stock_code(s_code, "SELL_CODE")
                if ce:
                    return (False, "BAD_SELL_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
        s_basket = sell_cfg.get("SELL_BASKET", [])
        s_basket_clean = []
        if s_basket is not None:
            if not isinstance(s_basket, list):
                return (False, "BAD_SELL_BASKET", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET 须为列表")
            for sc in s_basket:
                if (not isinstance(sc, str)) or (not sc.strip()):
                    return (False, "BAD_SELL_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET 含非字符串或空代码")
                ce = _validate_stock_code(sc, "SELL_BASKET")
                if ce:
                    return (False, "BAD_SELL_BASKET_CODE", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
                s_basket_clean.append(sc)
        if s_code and s_basket_clean:
            return (False, "BAD_SELL_MUTEX", "[AUTO_JSON] 铁锁5校验失败: SELL_CODE 与 SELL_BASKET 互斥")
        if "SELL_BASKET_REF" in sell_cfg and sell_cfg["SELL_BASKET_REF"] is not None:
            s_ref_chk = sell_cfg["SELL_BASKET_REF"]
            if not isinstance(s_ref_chk, dict):
                return (False, "BAD_SBASKET_REF", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET_REF 须为字典")
            for rk in s_ref_chk.keys():
                if (not isinstance(rk, str)) or (not rk.strip()):
                    return (False, "BAD_SBASKET_REF_KEY", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET_REF 含空键")
                ce = _validate_stock_code(rk, "SELL_BASKET_REF键")
                if ce:
                    return (False, "BAD_SBASKET_REF_KEY", "[AUTO_JSON] 铁锁5校验失败: {0}".format(ce))
        if "SELL_STRATEGY" in sell_cfg:
            s_strat = sell_cfg.get("SELL_STRATEGY")
            if (s_code or s_basket_clean) and s_strat not in _VALID_SELL_STRATEGIES:
                return (False, "BAD_SELL_STRAT", "[AUTO_JSON] 铁锁5校验失败: SELL_STRATEGY 非法")
            if s_strat not in ("", None) and s_strat not in _VALID_SELL_STRATEGIES:
                return (False, "BAD_SELL_STRAT", "[AUTO_JSON] 铁锁5校验失败: SELL_STRATEGY 非法")
        if "SELL_1455_MODE" in sell_cfg and sell_cfg["SELL_1455_MODE"] not in _VALID_1455_MODES:
            return (False, "BAD_1455_MODE", "[AUTO_JSON] 铁锁5校验失败: SELL_1455_MODE 非法")
        if "SELL_1455_YANG_SUBMODE" in sell_cfg and sell_cfg["SELL_1455_YANG_SUBMODE"] not in _VALID_YANG_SUBMODES:
            return (False, "BAD_YANG_SUBMODE", "[AUTO_JSON] 铁锁5校验失败: SELL_1455_YANG_SUBMODE 非法")
        if "SELL_BASKET_MODE" in sell_cfg and sell_cfg["SELL_BASKET_MODE"] not in _VALID_SELL_BASKET_MODES:
            return (False, "BAD_SBASKET_MODE", "[AUTO_JSON] 铁锁5校验失败: SELL_BASKET_MODE 非法")
        if "SELL_OPEN_INIT_LEVEL" in sell_cfg and sell_cfg["SELL_OPEN_INIT_LEVEL"] is not None:
            if sell_cfg["SELL_OPEN_INIT_LEVEL"] not in _VALID_SELL_INIT_LEVELS:
                return (False, "BAD_SELL_INIT_LVL", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_INIT_LEVEL 非法")
        for sfk in _V25_SELL_FLOAT_KEYS:
            if sfk in sell_cfg and sell_cfg[sfk] is not None:
                if not _v25_is_num(sell_cfg[sfk]):
                    return (False, "BAD_SELL_NUM", "[AUTO_JSON] 铁锁5校验失败: {0} 须为有限数值".format(sfk))
                fv = _safe_float(sell_cfg[sfk], None)
                if sfk == "SELL_2TO3_PM_MAX_PCT":
                    if fv is None or fv < -20.0 or fv > 20.0:
                        return (False, "BAD_PM_PCT", "[AUTO_JSON] 铁锁5校验失败: SELL_2TO3_PM_MAX_PCT 越界")
                elif sfk == "SELL_LINKED_BO_WARN_PCT":
                    if fv is None or fv < -1.0 or (fv < 0.0 and abs(fv + 1.0) > 1e-6) or fv > 10.0:
                        return (False, "BAD_LINKED_BO", "[AUTO_JSON] 铁锁5校验失败: SELL_LINKED_BO_WARN_PCT 须为 -1.0 或 [0, 10]")
                elif fv is None or fv < 0.0:
                    return (False, "BAD_SELL_NEG", "[AUTO_JSON] 铁锁5校验失败: {0} 不能为负".format(sfk))
        for sik in _V25_SELL_INT_KEYS:
            if sik in sell_cfg and sell_cfg[sik] is not None:
                if not _v25_is_int_strict(sell_cfg[sik]):
                    return (False, "BAD_SELL_INT", "[AUTO_JSON] 铁锁5校验失败: {0} 须为整数".format(sik))
                iv = sell_cfg[sik]
                if sik in ("SELL_GUARD_START_HHMM", "SELL_3TO4_REOPEN_START_HHMM", "SELL_20CM_TRAIL_START_HHMM", "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_PM_HHMM"):
                    if not _is_valid_hhmm_or_zero(iv):
                        return (False, "BAD_SELL_HHMM", "[AUTO_JSON] 铁锁5校验失败: {0} 时间格式非法".format(sik))
                elif sik == "SELL_3TO4_RISK7_CNT":
                    if iv < 0:
                        return (False, "BAD_RISK7", "[AUTO_JSON] 铁锁5校验失败: SELL_3TO4_RISK7_CNT 不能为负")
                elif sik == "SELL_OPEN_DELAY_SEC":
                    if iv < 0 or iv > 180:
                        return (False, "BAD_SELL_DELAY", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_DELAY_SEC 须在 [0, 180]")
                elif sik == "SELL_OPEN_UPTREND_MAX_SEC":
                    if iv < 0 or iv > 180:
                        return (False, "BAD_SELL_UPTREND_MAX", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_UPTREND_MAX_SEC 须在 [0, 180]")
                elif sik == "SELL_CHASE_STEP_SEC":
                    if iv < 2 or iv > 60:
                        return (False, "BAD_SELL_STEP", "[AUTO_JSON] 铁锁5校验失败: SELL_CHASE_STEP_SEC 须在 [2, 60]")
                elif sik == "SELL_HARD_FLOOR_SEC":
                    if iv < 0 or iv > 300:
                        return (False, "BAD_SELL_HFLOOR", "[AUTO_JSON] 铁锁5校验失败: SELL_HARD_FLOOR_SEC 须在 [0, 300]")
                elif iv < 1:
                    return (False, "BAD_SELL_INT_POS", "[AUTO_JSON] 铁锁5校验失败: {0} 须>=1".format(sik))
        for sbk in _V25_SELL_BOOL_KEYS:
            if sbk in sell_cfg and sell_cfg[sbk] is not None and (not isinstance(sell_cfg[sbk], bool)):
                return (False, "BAD_SELL_BOOL", "[AUTO_JSON] 铁锁5校验失败: {0} 须为布尔值".format(sbk))
        eff_delay_v = sell_cfg["SELL_OPEN_DELAY_SEC"] if ("SELL_OPEN_DELAY_SEC" in sell_cfg and sell_cfg["SELL_OPEN_DELAY_SEC"] is not None) else _safe_int(SELL_OPEN_DELAY_SEC, 3)
        eff_up_max_v = sell_cfg["SELL_OPEN_UPTREND_MAX_SEC"] if ("SELL_OPEN_UPTREND_MAX_SEC" in sell_cfg and sell_cfg["SELL_OPEN_UPTREND_MAX_SEC"] is not None) else _safe_int(SELL_OPEN_UPTREND_MAX_SEC, 0)
        eff_init_v = str(sell_cfg["SELL_OPEN_INIT_LEVEL"] if ("SELL_OPEN_INIT_LEVEL" in sell_cfg and sell_cfg["SELL_OPEN_INIT_LEVEL"] is not None) else (SELL_OPEN_INIT_LEVEL or "bid2")).strip().lower()
        if eff_up_max_v > 0 and eff_up_max_v < eff_delay_v:
            return (False, "BAD_SELL_UPTREND_RANGE", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_UPTREND_MAX_SEC({0}) 不得小于 SELL_OPEN_DELAY_SEC({1})".format(eff_up_max_v, eff_delay_v))
        if eff_init_v == "prebury" and eff_up_max_v > 0:
            return (False, "BAD_SELL_PREBURY_UPTREND", "[AUTO_JSON] 铁锁5校验失败: SELL_OPEN_INIT_LEVEL='prebury' 禁止开启 SELL_OPEN_UPTREND_MAX_SEC({0})".format(eff_up_max_v))

    return (True, "", "")


def _v25_log_reject_once(st, rej_key, msg):
    if st.get("auto_json_last_rej_key") != rej_key:
        st["auto_json_last_rej_key"] = rej_key
        _log(msg)


def _v25_capture_manual_boot_cfg(st):
    m_buy = bool(str(BUY_CODE or "").strip()) or bool([c for c in (BUY_BASKET or []) if c])
    m_sell = bool(str(SELL_CODE or "").strip()) or bool([c for c in (SELL_BASKET or []) if c])
    st["auto_json_manual_buy"] = m_buy
    st["auto_json_manual_sell"] = m_sell


def _v25_apply_payload_to_globals(today_str, buy_cfg, sell_cfg, inject_buy=True, inject_sell=True, force_buy_none=False, reset_buy_defaults=False, reset_sell_defaults=False):
    g = globals()
    g["TRADE_DATE"] = str(today_str)
    if inject_buy:
        if force_buy_none:
            g["BUY_MODE"] = "NONE"
            g["BUY_CODE"] = ""
            g["BUY_TRIGGER_PX"] = 0.0
            g["BUY_LIMIT_PX"] = 0.0
            g["BUY_OPEN_REF_PX"] = 0.0
            g["BUY_BASKET"] = []
            g["BUY_BASKET_REF"] = {}
        else:
            is_tail_buy = reset_buy_defaults or (str(buy_cfg.get("BUY_MODE") or "") == "TAIL_DIRECT")
            if is_tail_buy:
                g["BUY_CODE"] = ""
                g["BUY_BASKET"] = []
                g["BUY_BASKET_REF"] = {}
                g["BUY_TRIGGER_PX"] = 0.0
                g["BUY_LIMIT_PX"] = 0.0
                g["BUY_OPEN_REF_PX"] = 0.0
                g["BUY_OPEN_MAX_CHASE_PCT"] = 1.5
                g["BUY_CANCEL_HHMM"] = 1500
                g["BUY_FIXED_SHARES"] = 0
                g["BUY_MAX_CASH"] = 0.0
                g["BUY_CASH_RATIO"] = 0.995
                g["BUY_MIN_CASH"] = 5000.0
                g["BUY_OPEN_PRE_BURY"] = False
                g["BUY_SWAP_INCREMENTAL"] = False
                g["BUY_BREAKOUT_CHASE_ONCE"] = False
            for k in _V25_BUY_STR_KEYS:
                if k in buy_cfg and buy_cfg[k] is not None:
                    if k == "BUY_STRATEGY" and (not str(buy_cfg[k]).strip()):
                        continue
                    g[k] = str(buy_cfg[k])
            for k in _V25_BUY_FLOAT_KEYS:
                if k in buy_cfg and buy_cfg[k] is not None:
                    g[k] = float(buy_cfg[k])
            for k in _V25_BUY_INT_KEYS:
                if k in buy_cfg and buy_cfg[k] is not None:
                    g[k] = int(buy_cfg[k])
            for k in _V25_BUY_BOOL_KEYS:
                if k in buy_cfg and buy_cfg[k] is not None:
                    g[k] = bool(buy_cfg[k])
            if "BUY_BASKET" in buy_cfg and isinstance(buy_cfg["BUY_BASKET"], list):
                g["BUY_BASKET"] = [str(x) for x in buy_cfg["BUY_BASKET"] if str(x or "").strip()]
            if "BUY_BASKET_REF" in buy_cfg and isinstance(buy_cfg["BUY_BASKET_REF"], dict):
                g["BUY_BASKET_REF"] = dict(buy_cfg["BUY_BASKET_REF"])
    if inject_sell:
        if reset_sell_defaults:
            g["SELL_CODE"] = ""
            g["SELL_STRATEGY"] = "s_5ban"
            g["SELL_PRE_CLOSE"] = 0.0
            g["SELL_ZT_PX"] = 0.0
            g["SELL_0925_CUT_BELOW"] = 0.0
            g["SELL_0925_TP_ABOVE"] = 0.0
            g["SELL_PRE_LIMIT_TP_PX"] = 0.0
            g["SELL_1030_VWAP_CUT"] = False
            g["SELL_1430_ZHA_BAN_RUN"] = False
            g["SELL_1430_REQUIRE_1030_ZT"] = True
            g["SELL_GUARD_START_HHMM"] = 0
            g["SELL_1455_MODE"] = "NONE"
            g["SELL_BASKET"] = []
            g["SELL_BASKET_REF"] = {}
            g["SELL_OPEN_DELAY_SEC"] = 0
            g["SELL_OPEN_UPTREND_MAX_SEC"] = 0
            g["SELL_OPEN_INIT_LEVEL"] = "bid2"
            g["SELL_CHASE_STEP_SEC"] = 6
            g["SELL_HARD_FLOOR_SEC"] = 12
            g["SELL_LINKED_BO_WARN_PCT"] = -1.0
            g["SELL_V232_3TO4_ENABLED"] = False
            g["SELL_V232_20CM_ENABLED"] = False
            g["SELL_V232_2TO3_ENABLED"] = False
            g["SELL_V232_DULI_20CM_ENABLED"] = False
        for k in _V25_SELL_STR_KEYS:
            if k in sell_cfg and sell_cfg[k] is not None:
                if k == "SELL_STRATEGY" and (not str(sell_cfg[k]).strip()):
                    continue
                g[k] = str(sell_cfg[k])
        for k in _V25_SELL_FLOAT_KEYS:
            if k in sell_cfg and sell_cfg[k] is not None:
                g[k] = float(sell_cfg[k])
        for k in _V25_SELL_INT_KEYS:
            if k in sell_cfg and sell_cfg[k] is not None:
                g[k] = int(sell_cfg[k])
        for k in _V25_SELL_BOOL_KEYS:
            if k in sell_cfg and sell_cfg[k] is not None:
                g[k] = bool(sell_cfg[k])
        if "SELL_BASKET" in sell_cfg and isinstance(sell_cfg["SELL_BASKET"], list):
            g["SELL_BASKET"] = [str(x) for x in sell_cfg["SELL_BASKET"] if str(x or "").strip()]
        if "SELL_BASKET_REF" in sell_cfg and isinstance(sell_cfg["SELL_BASKET_REF"], dict):
            g["SELL_BASKET_REF"] = dict(sell_cfg["SELL_BASKET_REF"])

# --- [02_broker_and_clock.py] ---
def _now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _now_ms_str():
    now = datetime.now()
    ms = int(getattr(now, "microsecond", 0) // 1000)
    return "{0}.{1:03d}".format(now.strftime("%H:%M:%S"), ms)


def _now_epoch_ms():
    try:
        dt = datetime.now()
        return int(dt.timestamp() * 1000.0)
    except Exception:
        try:
            dt = datetime.now()
            return (dt.hour * 3600 + dt.minute * 60 + dt.second) * 1000 + int(getattr(dt, "microsecond", 0) // 1000)
        except Exception:
            return 0


def _swap_delta_ms(st):
    cur_ms = _now_epoch_ms()
    prev_ms = st.get("swap_last_ms_ts")
    st["swap_last_ms_ts"] = cur_ms
    if prev_ms is None or cur_ms < prev_ms:
        return 0
    return int(cur_ms - prev_ms)


def _append_swap_ms_log(event_dict):
    """Exception-safe 1-line JSONL logger for [SWAP_MS] timing events."""
    try:
        if not isinstance(event_dict, dict):
            return
        bdir = str(BRIDGE_DIR or "").strip()
        if not bdir:
            return
        if os.name != "nt" and bdir.startswith("\\\\"):
            return
        now_dt = datetime.now()
        ymd = now_dt.strftime("%Y%m%d")
        ms = int(getattr(now_dt, "microsecond", 0) // 1000)
        ts_cst = "{0}.{1:03d}".format(now_dt.strftime("%Y-%m-%d %H:%M:%S"), ms)
        rec = {
            "ts_cst": str(event_dict.get("ts_cst") or ts_cst),
            "event": str(event_dict.get("event") or ""),
            "code": str(event_dict.get("code") or ""),
            "order_id": str(event_dict.get("order_id") or ""),
            "traded_vol": _safe_int(event_dict.get("traded_vol"), 0),
            "traded_px": _safe_float(event_dict.get("traded_px"), 0.0),
            "available": _safe_float(event_dict.get("available"), 0.0),
            "delta_ms": event_dict.get("delta_ms"),
            "dry_run": bool(event_dict.get("dry_run", DRY_RUN)),
        }
        for ext_k in ("side", "slip_pct", "ref_label", "fill_px", "ref_px", "buy_code", "dist_pct", "warn_pct"):
            if ext_k in event_dict:
                rec[ext_k] = event_dict[ext_k]
        if not os.path.exists(bdir):
            os.makedirs(bdir, exist_ok=True)
        log_p = os.path.join(bdir, "swap_ms_log_{0}.jsonl".format(ymd))
        line_b = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        with open(log_p, "ab") as f:
            f.write(line_b)
    except Exception:
        pass


def _today_str():
    return datetime.now().strftime("%Y-%m-%d")


def _hhmmss_int():
    now = datetime.now()
    return now.hour * 10000 + now.minute * 100 + now.second


def _now_sec():
    now = datetime.now()
    return now.hour * 3600 + now.minute * 60 + now.second


def _to_trading_sec(sec):
    """将午休 11:30:00-13:00:00 (5400秒) 折叠为 0, 防跨午休误判超时撤单"""
    if sec >= 46800:
        return sec - 5400
    if sec > 41400:
        return 41400
    return sec


def _trading_now_sec():
    return _to_trading_sec(_now_sec())


def _elapsed_sec_safe(obj, key, now_tsec):
    ts = int(obj.get(key, 0))
    if ts > 0 and now_tsec < ts:
        obj[key] = now_tsec
        return 0
    return now_tsec - ts


_LOG_RING = []
_LOG_MIRROR_MAX_LINES = 250
_LOG_MIRROR_PAD_LEN = [4096]
_LOG_MIRROR_FAIL_UNTIL = [0]


def _flush_log_mirror():
    """纯wb单向写回Mac日志镜像(带单调递增空格填充防RDP残余尾字节), 严禁threading防大QMT定时器失灵"""
    try:
        if (os.name != "nt") and (not LOG_MIRROR_FORCE_WRITE):
            return
        log_p = str(LOG_MIRROR_PATH or "").strip()
        if not log_p:
            return
        if (not LOG_MIRROR_FORCE_WRITE) and _LOG_MIRROR_FAIL_UNTIL[0] > 0:
            now_s = _now_sec()
            if 0 < (_LOG_MIRROR_FAIL_UNTIL[0] - now_s) <= 120:
                return
            _LOG_MIRROR_FAIL_UNTIL[0] = 0
        raw_b = ("\n".join(_LOG_RING) + "\n").encode("utf-8", "replace")
        if len(raw_b) + 64 > _LOG_MIRROR_PAD_LEN[0]:
            _LOG_MIRROR_PAD_LEN[0] = len(raw_b) + 1024
        target_len = _LOG_MIRROR_PAD_LEN[0]
        if len(raw_b) + 1 < target_len:
            padded_b = raw_b + (b" " * (target_len - len(raw_b) - 1)) + b"\n"
        else:
            padded_b = raw_b
        with open(log_p, "wb") as f:
            f.write(padded_b)
    except Exception:
        if not LOG_MIRROR_FORCE_WRITE:
            _LOG_MIRROR_FAIL_UNTIL[0] = _now_sec() + 60


def _log(msg):
    line = "[{0}][{1}] {2}".format(_now_str(), STRAT_TAG, msg)
    print(line)
    try:
        _LOG_RING.append(line)
        if len(_LOG_RING) > _LOG_MIRROR_MAX_LINES:
            del _LOG_RING[:len(_LOG_RING) - _LOG_MIRROR_MAX_LINES]
        _flush_log_mirror()
    except Exception:
        pass


def _epoch_val_to_date_ts(dt_cls, val):
    """将 13位毫秒或10位秒级 epoch 转为 (YYYY-MM-DD, sec), 不匹配返回 None"""
    if 1e12 <= val < 1e13:
        ts_sec = val / 1000.0
        dt = dt_cls.fromtimestamp(ts_sec)
        return (dt.strftime("%Y-%m-%d"), ts_sec)
    if 1e9 <= val < 1e11:
        dt = dt_cls.fromtimestamp(val)
        return (dt.strftime("%Y-%m-%d"), val)
    return None


def _parse_tick_timestamp(tk):
    """解析 tick 中 timetag/time 字段, 返回 (YYYY-MM-DD日期串或None, epoch秒或None)"""
    if not isinstance(tk, dict):
        return (None, None)
    raw = tk.get("timetag")
    if raw is None or raw == "" or (isinstance(raw, (int, float)) and (not isinstance(raw, bool)) and raw <= 0):
        raw = tk.get("time")
    if raw is None or raw == "" or isinstance(raw, bool):
        return (None, None)
    try:
        dt_cls = type(datetime.now())
    except Exception:
        return (None, None)
    if isinstance(raw, (int, float)):
        val = float(raw)
        if (not math.isfinite(val)) or val <= 0.0:
            return (None, None)
        if (1e12 <= val < 1e13) or (1e9 <= val < 1e11):
            try:
                return _epoch_val_to_date_ts(dt_cls, val)
            except Exception:
                return (None, None)
        if 19900101 <= val <= 20991231:
            s8 = str(int(val))
            return ("{0}-{1}-{2}".format(s8[:4], s8[4:6], s8[6:8]), None)
        if 19900101000000 <= val <= 20991231235959:
            raw = str(int(val))
        else:
            return (None, None)
    s = str(raw).strip()
    if not s:
        return (None, None)
    if s.replace(".", "", 1).isdigit():
        if "." in s:
            head, tail = s.split(".", 1)
            if head.isdigit() and len(head) == 14 and head[:2] in ("19", "20") and tail.isdigit():
                try:
                    us = int((tail + "000000")[:6])
                    dt = dt_cls(int(head[:4]), int(head[4:6]), int(head[6:8]), int(head[8:10]), int(head[10:12]), int(head[12:14]), us)
                    return (dt.strftime("%Y-%m-%d"), dt.timestamp())
                except Exception:
                    return (None, None)
        if s.isdigit() and len(s) == 8 and s[:2] in ("19", "20"):
            try:
                dt_cls(int(s[:4]), int(s[4:6]), int(s[6:8]))
                return ("{0}-{1}-{2}".format(s[:4], s[4:6], s[6:8]), None)
            except Exception:
                return (None, None)
        if s.isdigit() and len(s) == 14 and s[:2] in ("19", "20"):
            try:
                dt = dt_cls(int(s[:4]), int(s[4:6]), int(s[6:8]), int(s[8:10]), int(s[10:12]), int(s[12:14]))
                return (dt.strftime("%Y-%m-%d"), dt.timestamp())
            except Exception:
                return (None, None)
        try:
            res = _epoch_val_to_date_ts(dt_cls, float(s))
            if res is not None:
                return res
        except Exception:
            return (None, None)
        return (None, None)
    s_norm = s.replace("T", " ")
    y = m = d = 0
    rest = ""
    if len(s_norm) >= 8 and s_norm[:8].isdigit() and s_norm[:2] in ("19", "20"):
        y, m, d = int(s_norm[:4]), int(s_norm[4:6]), int(s_norm[6:8])
        rest = s_norm[8:].strip()
    elif (
        len(s_norm) >= 10
        and s_norm[4] in ("-", "/")
        and s_norm[7] in ("-", "/")
        and s_norm[:4].isdigit()
        and s_norm[5:7].isdigit()
        and s_norm[8:10].isdigit()
    ):
        y, m, d = int(s_norm[:4]), int(s_norm[5:7]), int(s_norm[8:10])
        rest = s_norm[10:].strip()
    else:
        return (None, None)
    try:
        dt_cls(y, m, d)
    except Exception:
        return (None, None)
    dstr = "{0:04d}-{1:02d}-{2:02d}".format(y, m, d)
    if (
        len(rest) >= 8
        and rest[2] == ":"
        and rest[5] == ":"
        and rest[:2].isdigit()
        and rest[3:5].isdigit()
        and rest[6:8].isdigit()
    ):
        hh, mm, ss = int(rest[:2]), int(rest[3:5]), int(rest[6:8])
        us = 0
        if len(rest) > 9 and rest[8] == ".":
            frac = ""
            for ch in rest[9:]:
                if ch.isdigit():
                    frac += ch
                else:
                    break
            if frac:
                us = int((frac + "000000")[:6])
        try:
            dt = dt_cls(y, m, d, hh, mm, ss, us)
            return (dstr, dt.timestamp())
        except Exception:
            return (dstr, None)
    if len(rest) == 6 and rest.isdigit():
        try:
            dt = dt_cls(y, m, d, int(rest[:2]), int(rest[2:4]), int(rest[4:6]))
            return (dstr, dt.timestamp())
        except Exception:
            return (dstr, None)
    return (dstr, None)


def _is_tick_fresh_today(tk, trade_date_str):
    """R5-P1-1+R6: 校验行情快照是否为当日行情; 缺timetag/time或1970零值哨兵默认放行兼容"""
    tick_date, _ = _parse_tick_timestamp(tk)
    if tick_date is None or tick_date < "2000-01-01":
        return True
    td = str(trade_date_str or "").strip()
    if not td:
        return True
    return tick_date >= td


def _warn_stale_tick_once(stock_code, tk):
    warned = _G_STATE.setdefault("stale_tick_warned", {})
    if not warned.get(stock_code):
        warned[stock_code] = True
        tt = tk.get("timetag") if isinstance(tk, dict) else None
        if tt is None and isinstance(tk, dict):
            tt = tk.get("time")
        _log("WARN 过滤隔日旧行情快照(拒绝污染intraday_high/触发条件单): {0} timetag={1} < TRADE_DATE={2}".format(
            stock_code, repr(tt), TRADE_DATE))


def _check_clock_drift(tk, trade_date_str):
    """V25.3: 仅在连续竞价09:30:05至11:30:00与13:00:05至14:56:50每60秒核对有符号时差(|drift|>8.0秒告警, 消除3秒行情正常延迟虚警)"""
    hhmmss = _hhmmss_int()
    if not ((93005 <= hhmmss <= 113000) or (130005 <= hhmmss <= 145650)):
        return
    tick_date, tick_ts = _parse_tick_timestamp(tk)
    if tick_ts is None or tick_date != str(trade_date_str or "").strip():
        return
    try:
        local_ts = datetime.now().timestamp()
    except Exception:
        return
    last_chk = _safe_float(_G_STATE.get("last_clock_drift_chk_ts"), 0.0)
    if last_chk > 0.0 and abs(local_ts - last_chk) < 60.0:
        return
    _G_STATE["last_clock_drift_chk_ts"] = local_ts
    signed_drift = float(tick_ts) - float(local_ts)
    _G_STATE["clock_drift_sec"] = _round2(signed_drift)
    if abs(signed_drift) > 8.0:
        if signed_drift > 0.0:
            direction = "本地云服务器时钟偏慢(高危,可能晚触发)"
        else:
            direction = "行情时间戳滞后于本地(本地偏快或封板/冷门无新成交)"
        _log("[CLOCK DRIFT WARNING] clock_drift_sec={0:+.2f}s (>8.0s) | {1} | 请核查Windows NTP校时!".format(
            signed_drift, direction))


def _get_fresh_tick_or_none(ticks, code):
    tk = _get_tick_dict(ticks, code)
    if not tk:
        return None
    if not _is_tick_fresh_today(tk, TRADE_DATE):
        _warn_stale_tick_once(code, tk)
        return None
    _check_clock_drift(tk, TRADE_DATE)
    return tk


def _hms_frac_to_sec_us(hh, mm, ss, frac_digits):
    if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
        us = int((frac_digits + "000000")[:6]) if frac_digits else 0
        return (hh * 3600 + mm * 60 + ss, us)
    return (-1, 0)


def _parse_order_insert_ts(o):
    """解析委托插入日期与时间(兼容 '9:30:05'/'93005'/'09:30:05.5'/'93005123'), 返回 (has_ts, sort_key)"""
    raw_d = str(getattr(o, "m_strInsertDate", "") or "").strip()
    ins_d = "".join(ch for ch in raw_d if ch.isdigit())
    if len(ins_d) >= 8:
        ins_d = ins_d[:8]
    elif not ins_d:
        ins_d = str(TRADE_DATE or "").replace("-", "")
    raw_t = str(getattr(o, "m_strInsertTime", "") or "").strip()
    if " " in raw_t:
        raw_t = raw_t.split()[-1]
    if (not raw_t) or raw_t.startswith("-"):
        return (False, (ins_d, 0, 0))
    sec = -1
    us = 0
    if ":" in raw_t:
        parts = raw_t.split(":")
        if len(parts) >= 3:
            h_d = "".join(ch for ch in parts[0] if ch.isdigit())
            m_d = "".join(ch for ch in parts[1] if ch.isdigit())
            s_raw, f_raw = parts[2].split(".", 1) if "." in parts[2] else (parts[2], "")
            s_d = "".join(ch for ch in s_raw if ch.isdigit())
            f_d = "".join(ch for ch in f_raw if ch.isdigit())
            if h_d and m_d and s_d:
                sec, us = _hms_frac_to_sec_us(int(h_d), int(m_d), int(s_d), f_d)
    else:
        h_raw, f_raw = raw_t.split(".", 1) if "." in raw_t else (raw_t, "")
        dig = "".join(ch for ch in h_raw if ch.isdigit())
        f_d = "".join(ch for ch in f_raw if ch.isdigit())
        if dig:
            if len(dig) <= 6:
                d6 = dig.zfill(6)
                tail_d = f_d
            else:
                d_norm = ("0" + dig) if (len(dig) in (7, 8) and dig[0] != "0" and int(dig[:2]) > 23) else dig
                d6 = d_norm[:6]
                tail_d = d_norm[6:] + f_d
            sec, us = _hms_frac_to_sec_us(int(d6[:2]), int(d6[2:4]), int(d6[4:6]), tail_d)
    if sec < 0:
        return (False, (ins_d, 0, 0))
    return (True, (ins_d, sec, us))


def _norm_cb_date_str(raw_dt):
    s = str(raw_dt or "").strip()
    if not s:
        return ""
    s = s.replace("/", "-")
    if len(s) >= 8 and s[:8].isdigit() and s[:2] in ("19", "20"):
        return "{0}-{1}-{2}".format(s[:4], s[4:6], s[6:8])
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return ""


def _round2(val):
    """标准四舍五入到分, 彻底消除银行家舍入(.xx5)造成的 1 分钱废单误差, 并过滤 NaN/Inf"""
    v = _safe_float(val, None)
    if v is None:
        return 0.0
    if v >= 0.0:
        return math.floor(v * 100.0 + 0.5 + 1e-9) / 100.0
    return -math.floor((-v) * 100.0 + 0.5 + 1e-9) / 100.0


def _is_star_market(stock_code):
    return _code6(stock_code).startswith(("688", "689"))


def _is_20cm(stock_code):
    return _code6(stock_code).startswith(("30", "68"))


def _limit_ratio(stock_code):
    return 0.20 if _is_20cm(stock_code) else 0.10


def _calc_zt_px(stock_code, pre_close):
    pc = _safe_pos_float(pre_close, 0.0)
    if pc <= 0.0:
        return 0.0
    return _round2(pc * (1.0 + _limit_ratio(stock_code)))


def _calc_dt_px(stock_code, pre_close):
    pc = _safe_pos_float(pre_close, 0.0)
    if pc <= 0.0:
        return 0.01
    return max(0.01, _round2(pc * (1.0 - _limit_ratio(stock_code))))


def _resolve_tick_limit_px(tk, keys, pre_close, is_upper=True):
    if not isinstance(tk, dict):
        return 0.0
    pc = _safe_pos_float(pre_close, 0.0)
    for k in keys:
        v = _safe_pos_float(tk.get(k), 0.0)
        if v <= 0.0:
            continue
        if pc > 0.0:
            if is_upper and (not (pc * 1.03 <= v <= pc * 1.35)):
                continue
            if (not is_upper) and (not (pc * 0.65 <= v <= pc * 0.97)):
                continue
        return _round2(v)
    return 0.0


def _resolve_eff_zt_cap(stock_code, limit_px, tk):
    pc_t = _safe_pos_float(tk.get("lastClose"), 0.0) if isinstance(tk, dict) else 0.0
    tk_up = _resolve_tick_limit_px(tk, ("upperLimit", "upStopPrice", "highLimit"), pc_t, is_upper=True)
    if tk_up > 0.0:
        return tk_up
    eff_cap = _safe_pos_float(limit_px, 0.0)
    if eff_cap <= 0.0 and pc_t > 0.0:
        eff_cap = _calc_zt_px(stock_code, pc_t)
    return eff_cap


def _resolve_eff_dt_floor(stock_code, pre_close, tk):
    pc_t = _safe_pos_float(pre_close, 0.0) or (_safe_pos_float(tk.get("lastClose"), 0.0) if isinstance(tk, dict) else 0.0)
    tk_dn = _resolve_tick_limit_px(tk, ("lowerLimit", "downStopPrice", "lowLimit"), pc_t, is_upper=False)
    if tk_dn > 0.0:
        return tk_dn
    return _calc_dt_px(stock_code, pc_t)


def _calc_pre_bury_buy_px(open_ref_px, limit_px, max_chase_pct):
    """09:26 黄金甜点预埋价: min(涨停, max(open*1.015, open+0.06), open*(1+max_chase_pct%))"""
    op = _safe_pos_float(open_ref_px, 0.0)
    if op <= 0.0:
        return 0.0
    gold_px = _round2(max(op * 1.015, op + 0.06))
    mcp = _safe_nonneg_float(max_chase_pct, 0.0)
    max_ok = _round2(op * (1.0 + mcp / 100.0))
    lim_px = min(gold_px, max_ok)
    zt = _safe_pos_float(limit_px, 0.0)
    if zt > 0.0:
        lim_px = min(lim_px, _round2(zt))
    return max(0.01, lim_px)


def _calc_safe_buy_px_from_bench(bench, zt_cap):
    """买笼子安全顶格: 兼顾低价股 max(基准*1.02, 基准+0.10), 保守取 max(1.018, +0.08) 且不超涨停"""
    b = _safe_pos_float(bench, 0.0)
    zc = _safe_pos_float(zt_cap, 0.0)
    if b <= 0.0:
        return _round2(zc) if zc > 0.0 else 0.0
    px = _round2(max(b * 1.018, b + 0.08))
    if zc > 0.0:
        px = min(px, _round2(zc))
    return max(0.01, px)


def _calc_safe_sell_px_from_bench(bench, dt_floor):
    """卖笼子安全底格: 兼顾低价股 min(基准*0.98, 基准-0.10), 保守取 min(0.982, -0.08) 且不破跌停"""
    df = _safe_pos_float(dt_floor, 0.0)
    floor_px = _round2(df) if df > 0.0 else 0.01
    b = _safe_pos_float(bench, 0.0)
    if b <= 0.0:
        return max(0.01, floor_px)
    px = _round2(min(b * 0.982, b - 0.08))
    return max(0.01, max(floor_px, px))


def _calc_yield_20cm_preopen_sell_px(bench, dt_floor):
    """S4.2 20cm 09:25让位清仓预埋卖价: max(dt_floor, _round2(open*0.988)), 留足0.8%卖笼子缓冲防57废单"""
    df = _safe_pos_float(dt_floor, 0.0)
    floor_px = _round2(df) if df > 0.0 else 0.01
    b = _safe_pos_float(bench, 0.0)
    if b <= 0.0:
        return max(0.01, floor_px)
    px = _round2(b * 0.988)
    return max(0.01, max(floor_px, px))


def _first_pos(arr, default=0.0):
    if not isinstance(arr, (list, tuple)) or len(arr) == 0:
        return default
    return _safe_pos_float(arr[0], default)


def _first_vol(arr, default=1.0):
    if not isinstance(arr, (list, tuple)) or len(arr) == 0:
        return default
    v = _safe_nonneg_float(arr[0], None)
    return default if v is None else v


def _calc_cage_buy_px(tick, zt_cap):
    """2% 价格笼子安全买价: 卖一 -> 买一 -> 最新价 -> 今开 -> 昨收 -> 涨停限价"""
    if not isinstance(tick, dict):
        tick = {}
    zc = _safe_pos_float(zt_cap, 0.0)
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    open_px = _safe_pos_float(tick.get("open"), 0.0)
    last_close = _safe_pos_float(tick.get("lastClose"), 0.0)
    ask1 = _first_pos(tick.get("askPrice"), 0.0)
    bid1 = _first_pos(tick.get("bidPrice"), 0.0)
    if ask1 > 0.0:
        return _calc_safe_buy_px_from_bench(ask1, zc)
    bench = bid1 if bid1 > 0.0 else (last_px if last_px > 0.0 else (open_px if open_px > 0.0 else last_close))
    if bench > 0.0:
        return _calc_safe_buy_px_from_bench(bench, zc)
    return _round2(zc) if zc > 0.0 else 0.0


def _calc_cage_sell_px(tick, dt_floor):
    """2% 价格笼子安全卖价: 买一 -> 卖一 -> 最新价 -> 今开 -> 昨收 -> 跌停底价"""
    if not isinstance(tick, dict):
        tick = {}
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    open_px = _safe_pos_float(tick.get("open"), 0.0)
    last_close = _safe_pos_float(tick.get("lastClose"), 0.0)
    bid1 = _first_pos(tick.get("bidPrice"), 0.0)
    ask1 = _first_pos(tick.get("askPrice"), 0.0)
    bench = bid1 if bid1 > 0.0 else (
        ask1 if ask1 > 0.0 else (
            last_px if last_px > 0.0 else (open_px if open_px > 0.0 else last_close)
        )
    )
    return _calc_safe_sell_px_from_bench(bench, dt_floor)


def _calc_sell_order_px(tick, dt_floor, pre_close, hhmmss):
    """14:57 后收盘集合竞价无 2% 笼子直接挂跌停价成交, 此前严格走 2% 笼子底格"""
    pc = _safe_pos_float(pre_close, 0.0)
    df = _safe_pos_float(dt_floor, 0.0)
    if hhmmss >= 145700 and pc > 0.0 and df > 0.0:
        return _round2(df)
    return _calc_cage_sell_px(tick, df)


def _calc_sell_ladder_px(tick, dt_floor, pre_close, hhmmss, level="bid2", zt_px=0.0):
    """V25.3 阶梯卖单取价: 支持 prebury/bid1/bid2/bid3/bid5/cage_floor, 强制 max(hard_cage_floor, min(zt_px, px)) 防57废单"""
    if not isinstance(tick, dict):
        tick = {}
    pc = _safe_pos_float(pre_close, 0.0)
    df = _safe_pos_float(dt_floor, 0.0)
    if hhmmss >= 145700 and pc > 0.0 and df > 0.0:
        return _round2(df)
    hard_cage_floor = _calc_cage_sell_px(tick, df)
    zt_cap = _safe_pos_float(zt_px, 0.0)
    lvl = str(level or "cage_floor").strip().lower()
    if lvl == "cage_floor":
        px = hard_cage_floor
    elif lvl == "prebury":
        bench = _safe_pos_float(tick.get("open"), 0.0) or _safe_pos_float(tick.get("lastPrice"), 0.0) or pc
        if hhmmss < 93000 and bench > 0.0:
            if SELL_STRATEGY == "s_4to5" and pc > 0.0 and bench < pc * 0.96:
                px = max(df if df > 0.0 else 0.01, _round2(bench * 0.985))
            else:
                px = _calc_yield_20cm_preopen_sell_px(bench, df)
            px = max(hard_cage_floor, _round2(px))
        else:
            lvl = "bid2"
            px = 0.0
    else:
        px = 0.0
    depth_map = {"bid1": 0, "bid2": 1, "bid3": 2, "bid5": 4}
    if lvl in depth_map:
        want_idx = depth_map[lvl]
        bids = tick.get("bidPrice")
        found_px = 0.0
        found_idx = -1
        if isinstance(bids, (list, tuple)) and len(bids) > 0:
            max_i = min(want_idx, len(bids) - 1)
            for j in range(max_i, -1, -1):
                cand = _safe_pos_float(bids[j], 0.0)
                if cand > 0.0:
                    found_px = cand
                    found_idx = j
                    break
        if found_px > 0.0:
            if found_idx < want_idx:
                px = _round2(found_px - 0.01 * (want_idx - found_idx))
            else:
                px = _round2(found_px)
        else:
            px = hard_cage_floor
    if px <= 0.0:
        px = hard_cage_floor
    if zt_cap > 0.0:
        px = min(_round2(zt_cap), px)
    px = max(hard_cage_floor, _round2(px))
    if zt_cap > 0.0:
        px = min(_round2(zt_cap), px)
    return max(0.01, _round2(px))


def _check_and_log_fill_slippage(is_buy, code, fill_px, ref_px, ref_label=""):
    """V25.3 成交滑点自动预警: 单边不利滑点超过 0.5% 输出 [SLIPPAGE_WARN] 并记入 SWAP_MS_LOG"""
    fpx = _safe_pos_float(fill_px, 0.0)
    rpx = _safe_pos_float(ref_px, 0.0)
    if fpx <= 0.0 or rpx <= 0.0:
        return 0.0
    slip_pct = (fpx / rpx - 1.0) * 100.0
    adverse = (slip_pct > 0.5) if is_buy else (slip_pct < -0.5)
    if adverse:
        side_cn = "买入" if is_buy else "卖出"
        lbl = str(ref_label or ("触发/开盘价" if is_buy else "开盘/触发价"))
        _log("[SLIPPAGE_WARN] {0} {1} 成交均价相对{2}滑点 {3:+.2f}% (超0.5%阈值)".format(
            side_cn, code, lbl, slip_pct))
        _append_swap_ms_log({
            "event": "slippage_warn",
            "side": "BUY" if is_buy else "SELL",
            "code": str(code or ""),
            "slip_pct": float("{0:.3f}".format(slip_pct)),
            "ref_label": lbl,
            "fill_px": _round2(fpx),
            "ref_px": _round2(rpx),
            "dry_run": DRY_RUN,
        })
    return slip_pct


def _is_sealed_zt(tick, zt_px):
    zp = _safe_pos_float(zt_px, 0.0)
    if (not isinstance(tick, dict)) or zp <= 0.0:
        return False
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    open_px = _safe_pos_float(tick.get("open"), 0.0)
    ref_px = last_px if last_px > 0.0 else open_px
    bid1 = _first_pos(tick.get("bidPrice"), 0.0)
    ask1_vol = _first_vol(tick.get("askVol"), 1.0)
    return (ref_px >= zp - 0.005) and (bid1 >= zp - 0.005) and (ask1_vol <= 0.0)


def _is_sealed_dt(tick, dt_floor):
    """封死跌停判定: 强制核验 ref_px > 0 与 ask1 > 0 防缺口快照误判 (lastPrice=0时回退open)"""
    df = _safe_pos_float(dt_floor, 0.0)
    if (not isinstance(tick, dict)) or df <= 0.0:
        return False
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    open_px = _safe_pos_float(tick.get("open"), 0.0)
    ref_px = last_px if last_px > 0.0 else open_px
    ask1 = _first_pos(tick.get("askPrice"), 0.0)
    bid1_vol = _first_vol(tick.get("bidVol"), 1.0)
    return (
        (ref_px > 0.0)
        and (ref_px <= df + 0.005)
        and (ask1 > 0.0)
        and (ask1 <= df + 0.005)
        and (bid1_vol <= 0.0)
    )


def _calc_vwap(tick, stock_code="", pre_close=0.0):
    """自适应计算当日分时均价线 VWAP (手/股100倍量纲自适应 + 涨跌停物理夹逼校验)"""
    if not isinstance(tick, dict):
        return 0.0
    amt = _safe_pos_float(tick.get("amount"), 0.0)
    vol = _safe_pos_float(tick.get("volume"), 0.0)
    last_px = _safe_pos_float(tick.get("lastPrice"), 0.0)
    if amt <= 0.0 or vol <= 0.0 or last_px <= 0.0:
        return 0.0
    ref_pre = _safe_pos_float(pre_close, 0.0) or _safe_pos_float(tick.get("lastClose"), 0.0)
    v1 = amt / vol
    v2 = amt / (vol * 100.0)
    if not (math.isfinite(v1) and math.isfinite(v2)):
        return 0.0
    cand = v2 if abs(v2 / last_px - 1.0) < abs(v1 / last_px - 1.0) else v1
    if not math.isfinite(cand):
        return 0.0
    if ref_pre > 0.0:
        lim = _limit_ratio(stock_code) if stock_code else 0.20
        lo = ref_pre * (1.0 - lim) * 0.99
        hi = ref_pre * (1.0 + lim) * 1.01
        if not (lo <= cand <= hi):
            return 0.0
        if not (0.65 * last_px <= cand <= 1.35 * last_px):
            return 0.0
        return cand
    return cand if (0.78 * last_px <= cand <= 1.22 * last_px) else 0.0


def _calc_buy_shares(stock_code, avail_cash, lim_px, cash_ratio=None, max_cash=None, fixed_shares=None):
    """计算合法买入股数(含科创板>=200/主板100整数倍/0.3%手续费缓冲), 返回 (shares, reason)"""
    if cash_ratio is None:
        cash_ratio = BUY_CASH_RATIO
    if max_cash is None:
        max_cash = BUY_MAX_CASH
    if fixed_shares is None:
        fixed_shares = BUY_FIXED_SHARES

    avail_cash = _safe_pos_float(avail_cash, 0.0)
    lim_px = _round2(_safe_pos_float(lim_px, 0.0))
    cash_ratio = min(1.0, _safe_pos_float(cash_ratio, 0.0))
    max_cash = _safe_nonneg_float(max_cash, 0.0)
    fixed_shares = max(0, _safe_int(fixed_shares, 0))

    if lim_px <= 0.0 or avail_cash <= 0.0 or cash_ratio <= 0.0:
        return (0, "限价或可用资金<=0")

    is_star = _is_star_market(stock_code)
    fee_buffer = max(10.0, avail_cash * 0.003)
    safe_avail = avail_cash - fee_buffer
    if safe_avail <= 0.0:
        return (0, "扣除手续费缓冲后可用资金<=0 (avail={0:.2f})".format(avail_cash))

    if fixed_shares > 0:
        req = int(fixed_shares)
        if is_star:
            if req < 200:
                return (0, "科创板 {0} 指定股数={1}<200股, 拒绝发废单".format(stock_code, req))
        elif req < 100 or (req % 100 != 0):
            return (0, "非科创板 {0} 指定股数={1}非100股整数倍, 拒绝发废单".format(stock_code, req))
        need_cash = req * lim_px
        if need_cash > safe_avail:
            return (0, "{0} 可用={1:.2f}(安全预算={2:.2f})不足以买指定{3}股(需{4:.2f})".format(
                stock_code, avail_cash, safe_avail, req, need_cash))
        if max_cash > 0.0 and need_cash > max_cash + 1e-6:
            return (0, "{0} 指定{1}股需{2:.2f}超过上限BUY_MAX_CASH={3:.2f}".format(
                stock_code, req, need_cash, max_cash))
        return (req, "OK")

    budget = min(avail_cash * cash_ratio, safe_avail)
    if max_cash > 0.0:
        budget = min(budget, max_cash)
    if budget <= 0.0:
        return (0, "可用预算<=0")

    raw_shares = int(budget / lim_px)
    if is_star:
        if raw_shares < 200:
            return (0, "科创板 {0} 预算{1:.2f}按{2:.2f}仅够{3}股<200股门槛, 拒绝发100股废单".format(
                stock_code, budget, lim_px, raw_shares))
        return (max(200, int(raw_shares // 100) * 100), "OK")

    shares = int(raw_shares // 100) * 100
    if shares < 100:
        return (0, "{0} 预算{1:.2f}按{2:.2f}不足1手(100股)".format(stock_code, budget, lim_px))
    return (shares, "OK")


def _calc_order_commit_cash(shares, limit_px):
    gross = float(max(0, _safe_int(shares, 0))) * _round2(limit_px)
    return gross + max(10.0, gross * 0.003)


def _get_ticks_safe(ContextInfo, codes):
    if not codes:
        return {}
    try:
        res = ContextInfo.get_full_tick(codes)
        return res if isinstance(res, dict) else {}
    except Exception as e:
        _log("ERR get_full_tick: {0}".format(e))
        return {}


def _get_tick_dict(ticks, code):
    if not isinstance(ticks, dict):
        return None
    tk = ticks.get(code)
    return tk if isinstance(tk, dict) else None


def _get_avail_and_frozen_safe():
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, "stock", "ACCOUNT")
        if isinstance(accts, (list, tuple)) and len(accts) > 0:
            aid_cfg = str(ACCOUNT_ID or "").strip()
            target = None
            for a in accts:
                aid = str(getattr(a, "m_strAccountID", "") or "").strip()
                if (not aid) or (aid == aid_cfg):
                    target = a
                    break
            if target is None and len(accts) == 1:
                target = accts[0]
            if target is not None:
                av = _safe_nonneg_float(getattr(target, "m_dAvailable", 0.0), 0.0)
                raw_frz = getattr(target, "m_dFrozenCash", None)
                frz = _safe_nonneg_float(raw_frz, None) if raw_frz is not None else None
                return (av, frz, True)
            if not _G_STATE.get("acct_mismatch_warned"):
                _G_STATE["acct_mismatch_warned"] = True
                _log("WARN 柜台返回多账号但未匹配到 ACCOUNT_ID={0}, 可用资金按0保护".format(aid_cfg))
            return (0.0, None, True)
    except Exception as e:
        _log("ERR _get_avail_cash: {0}".format(e))
    return (0.0, None, False)


def _get_avail_cash_safe():
    avail, _frz, ok = _get_avail_and_frozen_safe()
    return (avail, ok)


def _get_avail_cash():
    avail, _ = _get_avail_cash_safe()
    return avail


def _get_pos_volumes_safe(stock_code):
    """安全查询持仓, 返回 (tot_vol, can_vol, query_ok), 防 None/异常/脏数据误判零仓"""
    c6 = _code6(stock_code)
    tot_vol = 0
    can_vol = 0
    try:
        pos_list = get_trade_detail_data(ACCOUNT_ID, "stock", "POSITION")
        if not isinstance(pos_list, (list, tuple)):
            return (0, 0, False)
        for p in pos_list:
            if _code6(getattr(p, "m_strInstrumentID", "")) != c6:
                continue
            iv = _safe_int(getattr(p, "m_nVolume", None), None)
            if iv is None or iv < 0:
                return (0, 0, False)
            ic = _safe_int(getattr(p, "m_nCanUseVolume", 0), 0)
            if iv > 0:
                tot_vol += iv
            if ic > 0:
                can_vol += ic
        return (tot_vol, can_vol, True)
    except Exception as e:
        _log("ERR _get_pos_volumes: {0}".format(e))
        return (0, 0, False)


def _get_pos_volumes(stock_code):
    tot_vol, can_vol, _ = _get_pos_volumes_safe(stock_code)
    return (tot_vol, can_vol)


def _is_broker_account_empty_safe():
    """Fail-closed empty-account check for 14:55 TAIL_DIRECT: requires account online, 0 positions & 0 active orders."""
    if DRY_RUN:
        if SELL_CODE:
            sl_s = _G_STATE.get("sell_single") or {}
            if (not sl_s.get("sell_done")) and (not (sl_s.get("sell_active") and int(sl_s.get("sell_attempts", 0)) >= 1)):
                return (False, "DRY_SELL_PENDING:{0}".format(SELL_CODE))
        for sc in (SELL_BASKET or []):
            if sc:
                sl_b = (_G_STATE.get("sell_basket") or {}).get(sc) or {}
                if (not sl_b.get("sell_done")) and (not (sl_b.get("sell_active") and int(sl_b.get("sell_attempts", 0)) >= 1)):
                    return (False, "DRY_BASKET_SELL_PENDING:{0}".format(sc))
        return (True, "DRY_RUN_EMPTY")
    if not _is_account_online(None):
        return (False, "ACCOUNT_OFFLINE")
    try:
        pos_list = get_trade_detail_data(ACCOUNT_ID, "stock", "POSITION")
        if not isinstance(pos_list, (list, tuple)):
            return (False, "POS_QUERY_FAIL")
        for p in pos_list:
            iv = _safe_int(getattr(p, "m_nVolume", None), None)
            ic = _safe_int(getattr(p, "m_nCanUseVolume", 0), 0)
            if iv is None or iv < 0:
                return (False, "POS_DIRTY_VOL")
            if iv > 0 or ic > 0:
                return (False, "HAS_POS:{0}:{1}".format(_code6(getattr(p, "m_strInstrumentID", "")), iv))
        ord_list = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(ord_list, (list, tuple)):
            return (False, "ORD_QUERY_FAIL")
        for o in ord_list:
            st_v = _safe_int(getattr(o, "m_nOrderStatus", None), None)
            if st_v is None or st_v in _ACTIVE_OR_UNKNOWN_STATUSES:
                return (False, "HAS_ACTIVE_ORD:{0}:{1}".format(_code6(getattr(o, "m_strInstrumentID", "")), st_v))
        return (True, "EMPTY_VERIFIED")
    except Exception as e:
        _log("ERR _is_broker_account_empty_safe: {0}".format(e))
        return (False, "EXC:{0}".format(type(e).__name__))


def _is_broker_ready_for_1454_swap_safe(sell_code):
    """Fail-closed check for 14:54 FORCE_1454_SWAP: online, 0 active orders, single sellable (can_use>0) park holding == sell_code."""
    tgt_c6 = _code6(sell_code)
    if not tgt_c6:
        return (False, "EMPTY_SELL_CODE")
    if DRY_RUN:
        return (True, "DRY_RUN_1454_SWAP_OK")
    if not _is_account_online(None):
        return (False, "ACCOUNT_OFFLINE")
    try:
        pos_list = get_trade_detail_data(ACCOUNT_ID, "stock", "POSITION")
        if not isinstance(pos_list, (list, tuple)):
            return (False, "POS_QUERY_FAIL")
        matched_vol = 0
        matched_can = 0
        for p in pos_list:
            iv = _safe_int(getattr(p, "m_nVolume", None), None)
            ic = _safe_int(getattr(p, "m_nCanUseVolume", 0), 0)
            if iv is None or iv < 0 or ic < 0:
                return (False, "POS_DIRTY_VOL")
            if iv == 0 and ic == 0:
                continue
            pc6 = _code6(getattr(p, "m_strInstrumentID", ""))
            if pc6 == tgt_c6:
                matched_vol += iv
                matched_can += ic
            elif iv >= 100 or ic >= 100:
                return (False, "OTHER_POS:{0}:{1}".format(pc6, iv))
        if matched_vol < 100:
            return (False, "NO_TARGET_POS:{0}:{1}".format(tgt_c6, matched_vol))
        if matched_can <= 0:
            return (False, "T0_CAN_USE_ZERO:{0}".format(tgt_c6))
        if matched_can < (matched_vol // 100) * 100:
            return (False, "T0_PARTIAL_FROZEN:{0}:{1}/{2}".format(tgt_c6, matched_can, matched_vol))
        ord_list = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(ord_list, (list, tuple)):
            return (False, "ORD_QUERY_FAIL")
        for o in ord_list:
            st_v = _safe_int(getattr(o, "m_nOrderStatus", None), None)
            if st_v is None or st_v in _ACTIVE_OR_UNKNOWN_STATUSES:
                return (False, "HAS_ACTIVE_ORD:{0}:{1}".format(_code6(getattr(o, "m_strInstrumentID", "")), st_v))
            op_v = _safe_int(getattr(o, "m_nOpType", None), -1)
            off_v = _safe_int(getattr(o, "m_nOffsetFlag", None), -1)
            rmk_v = str(getattr(o, "m_strRemark", "") or "")
            tr_v = _safe_int(getattr(o, "m_nTradedVolume", 0), 0)
            is_buy_o = (op_v == 23) or (off_v == 48) or (BUY_TAG in rmk_v)
            if is_buy_o and (st_v in _ACTIVE_OR_FILLED_STATUSES or tr_v > 0):
                return (False, "HAS_MORNING_BUY_ORD:{0}:{1}".format(_code6(getattr(o, "m_strInstrumentID", "")), st_v))
        deal_list = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if not isinstance(deal_list, (list, tuple)):
            return (False, "DEAL_QUERY_FAIL")
        for d in deal_list:
            op_d = _safe_int(getattr(d, "m_nOpType", None), -1)
            off_d = _safe_int(getattr(d, "m_nOffsetFlag", None), -1)
            rmk_d = str(getattr(d, "m_strRemark", "") or "")
            vol_d = _safe_int(getattr(d, "m_nVolume", 0), 0)
            is_buy_d = (op_d == 23) or (off_d == 48) or (BUY_TAG in rmk_d)
            if is_buy_d and vol_d > 0:
                return (False, "HAS_MORNING_BUY_DEAL:{0}:{1}".format(_code6(getattr(d, "m_strInstrumentID", "")), vol_d))
        return (True, "SWAP_1454_VERIFIED:{0}:{1}".format(tgt_c6, matched_can))
    except Exception as e:
        _log("ERR _is_broker_ready_for_1454_swap_safe: {0}".format(e))
        return (False, "EXC:{0}".format(type(e).__name__))


def _is_account_online(ContextInfo):
    """R5-P0-1: 校验账户是否在线(ACCOUNT列表非空且命中ACCOUNT_ID; DRY_RUN=True豁免)"""
    if DRY_RUN:
        return True
    try:
        accts = get_trade_detail_data(ACCOUNT_ID, "stock", "ACCOUNT")
        if (not isinstance(accts, (list, tuple))) or len(accts) == 0:
            return False
        aid_cfg = str(ACCOUNT_ID or "").strip()
        for a in accts:
            if aid_cfg and str(getattr(a, "m_strAccountID", "") or "").strip() == aid_cfg:
                return True
        return False
    except Exception as e:
        _log("ERR _is_account_online: {0}".format(e))
        return False


def _extract_info_field(info, keys):
    if isinstance(info, dict):
        for k in keys:
            try:
                v = info.get(k)
            except Exception:
                v = None
            if v is not None and v != "":
                return v
    elif info is not None and (not isinstance(info, (str, bytes, int, float, bool))):
        for k in keys:
            try:
                v = getattr(info, k, None)
            except Exception:
                v = None
            if v is not None and v != "":
                return v
    return None


def _norm_err_code6(raw_code):
    s = str(raw_code or "").strip()
    if not s:
        return ""
    if "." in s:
        return _code6(s)
    if len(s) == 8 and s[:2].upper() in ("SH", "SZ", "BJ") and s[2:].isdigit():
        return s[2:]
    return s


def _classify_side_from_fields(remark, opt, side_str, op, off, direction):
    if (BUY_TAG in remark) or ("买" in opt) or (side_str == "BUY"):
        return False
    if (SELL_TAG in remark) or (TP_TAG in remark) or ("卖" in opt) or (side_str == "SELL"):
        return True
    if op == 23:
        return False
    if op == 24:
        return True
    if off == 48:
        return False
    if off == 49:
        return True
    return direction == 49


def _is_sell_row(row):
    remark = str(getattr(row, "m_strRemark", "") or getattr(row, "m_strOrderRemark", "") or "")
    opt = str(getattr(row, "m_strOptName", "") or "")
    return _classify_side_from_fields(
        remark,
        opt,
        "",
        _safe_int(getattr(row, "m_nOpType", None), -1),
        _safe_int(getattr(row, "m_nOffsetFlag", None), -1),
        _safe_int(getattr(row, "m_nDirection", None), -1),
    )


def _is_sell_deal_info(dealInfo):
    if dealInfo is None:
        return False
    remark = str(_extract_info_field(dealInfo, ("m_strRemark", "m_strOrderRemark", "remark", "userOrderId")) or "")
    opt = str(_extract_info_field(dealInfo, ("m_strOptName", "optName", "opt_name")) or "")
    side = str(_extract_info_field(dealInfo, ("side",)) or "").upper()
    return _classify_side_from_fields(
        remark,
        opt,
        side,
        _safe_int(_extract_info_field(dealInfo, ("m_nOpType", "opType", "op_type")), -1),
        _safe_int(_extract_info_field(dealInfo, ("m_nOffsetFlag", "offsetFlag", "m_eOffsetFlag")), -1),
        _safe_int(_extract_info_field(dealInfo, ("m_nDirection", "direction", "m_eDirection")), -1),
    )


def _row_trade_amt(row, vol, px_attr):
    ta = _safe_pos_float(getattr(row, "m_dTradeAmount", 0.0), 0.0)
    if ta > 0.0:
        return ta
    px = _safe_pos_float(getattr(row, px_attr, 0.0), 0.0)
    return float(vol) * px if px > 0.0 else 0.0


def _get_sold_progress_safe(stock_code):
    """查询当日累计卖出成交量与成交额(DEAL与已成/部成ORDER取较大值), 返回 (sold_vol, sold_amt, query_ok)"""
    c6 = _code6(stock_code)
    deal_vol = 0
    deal_amt = 0.0
    ord_vol = 0
    ord_amt = 0.0
    q_ok = False
    try:
        deals = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if isinstance(deals, (list, tuple)):
            q_ok = True
            for d in deals:
                if _code6(getattr(d, "m_strInstrumentID", "")) != c6 or (not _is_sell_row(d)):
                    continue
                v = _safe_int(getattr(d, "m_nVolume", 0), 0)
                if v > 0:
                    deal_vol += v
                    deal_amt += _row_trade_amt(d, v, "m_dPrice")
    except Exception as e:
        _log("ERR _get_sold_vol_safe DEAL: {0}".format(e))
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if isinstance(orders, (list, tuple)):
            q_ok = True
            for o in orders:
                if _code6(getattr(o, "m_strInstrumentID", "")) != c6 or (not _is_sell_row(o)):
                    continue
                st = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
                v = 0
                if st == 56:
                    v = max(_safe_int(getattr(o, "m_nVolumeTraded", 0), 0), _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
                elif st in (52, 53, 55):
                    v = _safe_int(getattr(o, "m_nVolumeTraded", 0), 0)
                if v > 0:
                    ord_vol += v
                    ord_amt += _row_trade_amt(o, v, "m_dTradedPrice")
    except Exception as e:
        _log("ERR _get_sold_vol_safe ORDER: {0}".format(e))
    return (max(deal_vol, ord_vol), max(deal_amt, ord_amt), q_ok)


def _get_sold_vol_safe(stock_code):
    """查询当日累计卖出成交量(DEAL与已成/部成ORDER取较大值), 返回 (sold_vol, query_ok)"""
    sv, _sa, q_ok = _get_sold_progress_safe(stock_code)
    return (sv, q_ok)


def _get_total_sell_amt_safe():
    tot = 0.0
    ok_any = False
    for sc in _get_all_sell_codes():
        _sv, sa, q_ok = _get_sold_progress_safe(sc)
        if q_ok:
            ok_any = True
            tot += sa
    return (tot, ok_any)


def _confirm_zero_pos(ContextInfo, slot, stock_code, context_label=""):
    """R5-P0-1: 断线重连防误锁 sell_done(需account在线且>=3次确认或DEAL覆盖peak_pos)"""
    if DRY_RUN:
        return True
    if not _is_account_online(ContextInfo):
        slot["zero_pos_streak"] = 0
        if not slot.get("offline_warned"):
            slot["offline_warned"] = True
            _log("WARN 断线/账户未在线(ACCOUNT为空或未命中{0}), 跳过 {1} 持仓归零确认!".format(
                ACCOUNT_ID, stock_code))
        return False
    slot["offline_warned"] = False
    slot["zero_pos_streak"] = int(slot.get("zero_pos_streak", 0)) + 1
    peak = int(slot.get("peak_pos", 0))
    raw_base_sold = slot.get("base_sold_vol", 0)
    deal_covered = False
    if peak > 0 and (raw_base_sold is not None):
        sold_vol, q_ok = _get_sold_vol_safe(stock_code)
        if q_ok and (sold_vol - int(raw_base_sold)) >= peak:
            deal_covered = True
    if deal_covered or slot["zero_pos_streak"] >= 3:
        slot["sell_done"] = True
        slot["sell_attempts"] = 99
        tag_desc = "DEAL成交已覆盖原持仓{0}股".format(peak) if deal_covered else "连续{0}次在线确认持仓归零".format(
            slot["zero_pos_streak"])
        _log("{0} {1} ({2}), 锁定 sell_done=True".format(
            context_label or "卖出守卫持仓归零:", stock_code, tag_desc))
        return True
    if slot["zero_pos_streak"] == 1:
        _log("WARN {0} 持仓首帧读数为0(在线第1/3次确认中, 暂不锁死sell_done防闪断): {1}".format(
            stock_code, context_label or "等待复核"))
    return False


def _order_remark(o):
    rem = str(getattr(o, "m_strRemark", "") or getattr(o, "m_strOrderRemark", "") or "")
    return rem + "|" + str(getattr(o, "m_strOptName", "") or "")


def _order_key(o, idx):
    oid = str(getattr(o, "m_strOrderSysID", "") or getattr(o, "m_strOrderID", "") or "").strip()
    if oid and oid != "0":
        return oid
    c6 = _code6(getattr(o, "m_strInstrumentID", ""))
    oref = str(getattr(o, "m_strOrderRef", "") or "")
    if oref:
        return "REF_{0}_{1}".format(c6, oref)
    ins_dt = str(getattr(o, "m_strInsertDate", "") or "")
    ins_tm = str(getattr(o, "m_strInsertTime", "") or "")
    vol_orig = str(getattr(o, "m_nVolumeTotalOriginal", "") or "")
    px = str(getattr(o, "m_dLimitPrice", "") or "")
    if ins_tm or vol_orig or px:
        return "SIG_{0}_{1}_{2}_{3}_{4}_{5}".format(c6, ins_dt, ins_tm, vol_orig, px, _order_remark(o))
    return "ROW_{0}_{1}".format(idx, c6)


def _has_order_with_statuses_safe(stock_code, tag, statuses):
    c6 = _code6(stock_code)
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (False, False)
        for o in orders:
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status in statuses and (tag in _order_remark(o)):
                return (True, True)
        return (False, True)
    except Exception as e:
        _log("ERR _has_order_with_statuses: {0}".format(e))
        return (False, False)


def _has_order_with_statuses(stock_code, tag, statuses):
    found, _ = _has_order_with_statuses_safe(stock_code, tag, statuses)
    return found


def _has_active_or_filled_order(stock_code, tag=STRAT_TAG):
    return _has_order_with_statuses(stock_code, tag, _ACTIVE_OR_FILLED_STATUSES)


def _has_active_order(stock_code, tag=STRAT_TAG):
    return _has_order_with_statuses(stock_code, tag, _ACTIVE_ORDER_STATUSES)


def _inspect_orders(stock_code, tag_filter, handled_oids, include_53_as_can=False):
    """查询某标的+tag下未处理过的委托状态: 返回 (active_or_filled_cnt, rej57_keys, can54_keys)"""
    c6 = _code6(stock_code)
    active_cnt = 0
    rej_keys = []
    can_keys = []
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (0, [], [])
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if tag_filter and (tag_filter not in _order_remark(o)):
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            okey = _order_key(o, idx)
            if okey in handled_oids:
                continue
            if status == 53 and include_53_as_can:
                can_keys.append(okey)
            elif status in _ACTIVE_OR_FILLED_STATUSES:
                active_cnt += 1
            elif status == 57:
                rej_keys.append(okey)
            elif status == 54:
                can_keys.append(okey)
    except Exception as e:
        _log("ERR _inspect_orders: {0}".format(e))
    return (active_cnt, rej_keys, can_keys)


def _snapshot_terminal_oids(stock_code, handled_oids):
    """启动时快照已终结的历史 53/54/57 委托号, 避免重启后误把旧废单当新废单重发"""
    c6 = _code6(stock_code)
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if _safe_int(getattr(o, "m_nOrderStatus", -1), -1) in (53, 54, 57):
                handled_oids[_order_key(o, idx)] = True
    except Exception:
        pass


def _cancel_orders(ContextInfo, stock_code, tag_filter=None, exclude_tag=None, record_oids=None):
    """撤掉指定股票的可撤委托(48/49/50/55); 14:57-15:00 收盘集合竞价硬禁撤单"""
    hhmmss = _hhmmss_int()
    if 145700 <= hhmmss <= 150030:
        return 0
    c6 = _code6(stock_code)
    cnt = 0
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return 0
        for idx, o in enumerate(orders):
            inst = _code6(getattr(o, "m_strInstrumentID", ""))
            remark = _order_remark(o)
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            oid = str(getattr(o, "m_strOrderSysID", "") or "").strip()
            if inst != c6 or status not in _CANCELABLE_STATUSES:
                continue
            if tag_filter and (tag_filter not in remark):
                continue
            if exclude_tag and (exclude_tag in remark):
                continue
            if (not oid) or oid == "0":
                _log("WARN 委托尚未获得柜台合同号(m_strOrderSysID为空, status={0}), 等待回报后再撤: {1} remark={2}".format(
                    status, stock_code, remark))
                continue
            okey = _order_key(o, idx)
            if DRY_RUN:
                _log("[DRY_RUN演练撤单] {0} oid={1} remark={2}".format(stock_code, oid, remark))
                if isinstance(record_oids, dict):
                    record_oids[okey] = True
                cnt += 1
            else:
                try:
                    cres = cancel(oid, ACCOUNT_ID, "stock", ContextInfo)
                    if cres is False:
                        _log("WARN cancel返回False(未发撤单或不可撤): {0} oid={1} remark={2}".format(
                            stock_code, oid, remark))
                    else:
                        _log("[LIVE已发撤单] {0} oid={1} remark={2}".format(stock_code, oid, remark))
                        if isinstance(record_oids, dict):
                            record_oids[okey] = True
                        cnt += 1
                except Exception as ce:
                    _log("ERR cancel {0} oid={1}: {2}".format(stock_code, oid, ce))
    except Exception as e:
        _log("ERR _cancel_orders: {0}".format(e))
    return cnt


def _send_order(ContextInfo, is_buy, stock_code, limit_px, shares, reason, tag=STRAT_TAG):
    op_type = 23 if is_buy else 24
    side = "BUY" if is_buy else "SELL"
    px = _round2(limit_px)
    if is_buy:
        if _is_star_market(stock_code):
            if shares < 200:
                _log("SKIP BUY {0}: 科创板股数={1}<200 ({2})".format(stock_code, shares, reason))
                return False
        elif shares < 100 or (shares % 100 != 0):
            _log("SKIP BUY {0}: 股数={1} 不符100股整数倍 ({2})".format(stock_code, shares, reason))
            return False
    if shares <= 0 or px <= 0.0:
        _log("SKIP {0} {1}: 股数={2} 限价={3:.2f} 无效 ({4})".format(side, stock_code, shares, px, reason))
        return False
    if DRY_RUN:
        _log("[DRY_RUN演练-未发真单] {0} {1} 股数={2} 限价={3:.2f} 原因={4}".format(
            side, stock_code, shares, px, reason))
        return True
    c6_so = _code6(stock_code)
    try:
        ord_chk = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
    except Exception as e_dup:
        _log("ERR [防双实例重单拦截] 下单前查询委托异常, 拒发防重单: {0} {1}".format(stock_code, e_dup))
        return False
    if not isinstance(ord_chk, (list, tuple)):
        _log("WARN [防双实例重单拦截] 下单前委托查询返回空/非列表(瞬断保护), 暂缓发单: {0}".format(stock_code))
        return False
    match_tag = BUY_TAG if is_buy else (TP_TAG if tag == TP_TAG else SELL_TAG)
    for o_dup in ord_chk:
        if _code6(getattr(o_dup, "m_strInstrumentID", "")) != c6_so:
            continue
        st_dup = _safe_int(getattr(o_dup, "m_nOrderStatus", -1), -1)
        if st_dup in _ACTIVE_OR_UNKNOWN_STATUSES and (match_tag in _order_remark(o_dup)):
            oid_dup = str(getattr(o_dup, "m_strOrderSysID", "") or getattr(o_dup, "m_strOrderID", "") or "")
            _log("!!!!!! [防双实例重单拦截] 账户 {0} 对 {1} 已有同向在途单(tag={2}, oid={3}, status={4}), 疑似双实例运行! 强制拒发!".format(
                ACCOUNT_ID, stock_code, match_tag, oid_dup, st_dup))
            return False
    if is_buy and BUY_FIXED_SHARES > 0 and tag in (BUY_TAG, BUY_CHASE_TAG) and (BUY_MODE != "BASKET"):
        tot_b_now, _, pos_b_ok = _get_pos_volumes_safe(stock_code)
        if pos_b_ok and tot_b_now >= int(BUY_FIXED_SHARES):
            _log("[防双实例重单拦截] {0} 持仓({1}股)已达 BUY_FIXED_SHARES={2}, 拒发重复买单!".format(
                stock_code, tot_b_now, BUY_FIXED_SHARES))
            return False
    _G_STATE["inflight_order"] = {
        "code6": _code6(stock_code),
        "is_buy": bool(is_buy),
        "tag": tag,
        "errored": False,
    }
    try:
        passorder(op_type, 1101, ACCOUNT_ID, stock_code, 11, px, shares, tag, 2, tag, ContextInfo)
        infl = _G_STATE.get("inflight_order")
        if isinstance(infl, dict) and infl.get("errored"):
            _log("[LIVE柜台同步预检拒单拦截] {0} {1} 股数={2} 限价={3:.2f} tag={4}".format(
                side, stock_code, shares, px, tag))
            return False
        _log("[LIVE已发实盘委托] {0} {1} 股数={2} 限价={3:.2f} tag={4} 原因={5}".format(
            side, stock_code, shares, px, tag, reason))
        if (BUY_MODE not in ("NONE", "TAIL_DIRECT") or SELL_1455_MODE == "FORCE_1454_SWAP") and (bool(SELL_CODE) or bool(SELL_BASKET)):
            side_cn = "买单发出" if is_buy else "卖单发出"
            _log("[SWAP_MS] {0}@{1} {2} 股数={3} 限价={4:.2f} tag={5}".format(
                side_cn, _now_ms_str(), stock_code, shares, px, tag))
            _append_swap_ms_log({
                "event": "buy_order_sent" if is_buy else "sell_order_sent",
                "code": stock_code,
                "order_id": tag,
                "traded_vol": shares,
                "traded_px": px,
                "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
                "delta_ms": _swap_delta_ms(_G_STATE),
                "dry_run": DRY_RUN,
            })
        return True
    except Exception as e:
        _log("ERR passorder {0} {1}: {2}".format(side, stock_code, e))
        return False
    finally:
        _G_STATE["inflight_order"] = None


def _on_quote_noop(*args, **kwargs):
    """大 QMT subscribe_quote 必填空回调, 防底层 C++ 推送调用 None 报 TypeError"""
    pass


def _call_subscribe_whole_quote(ContextInfo, subs):
    whole_fn = getattr(ContextInfo, "subscribe_whole_quote", None)
    if callable(whole_fn):
        try:
            whole_fn(subs, callback=_on_quote_noop)
        except TypeError:
            try:
                whole_fn(subs, _on_quote_noop)
            except Exception as e2:
                _log("WARN subscribe_whole_quote: {0}".format(e2))
        except Exception as e:
            _log("WARN subscribe_whole_quote: {0}".format(e))


def _subscribe_realtime_quotes(ContextInfo, subs):
    """R5-P1-1+真机实测修补: 主动调用 subscribe_quote 并传 callback=_on_quote_noop 防 NoneType 报错"""
    if not subs:
        return
    sub_fn = getattr(ContextInfo, "subscribe_quote", None)
    if callable(sub_fn):
        ok_any = False
        for c in subs:
            try:
                sub_fn(c, period="tick", callback=_on_quote_noop)
                ok_any = True
            except TypeError:
                try:
                    sub_fn(c, "tick", "", 0, _on_quote_noop)
                    ok_any = True
                except TypeError:
                    try:
                        sub_fn(c, "tick", "", _on_quote_noop)
                        ok_any = True
                    except Exception as e3:
                        _log("WARN subscribe_quote({0}): {1}".format(c, e3))
                except Exception as e2:
                    _log("WARN subscribe_quote({0}): {1}".format(c, e2))
            except Exception as e:
                _log("WARN subscribe_quote({0}): {1}".format(c, e))
        if not ok_any:
            _call_subscribe_whole_quote(ContextInfo, subs)
    else:
        _call_subscribe_whole_quote(ContextInfo, subs)
    try:
        ContextInfo.set_universe(subs)
    except Exception:
        pass

# --- [03_ledger_and_reconcile.py] ---
def _lookup_buy_deal_amt_by_oid(c6, tag_filter):
    deal_map = {}
    try:
        deals = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if not isinstance(deals, (list, tuple)):
            return deal_map
        for d in deals:
            if _code6(getattr(d, "m_strInstrumentID", "")) != c6 or _is_sell_row(d):
                continue
            d_rem = str(getattr(d, "m_strRemark", "") or getattr(d, "m_strOrderRemark", "") or "").strip()
            if tag_filter and d_rem and (tag_filter not in d_rem):
                continue
            oid = str(getattr(d, "m_strOrderSysID", "") or getattr(d, "m_strOrderID", "") or "").strip()
            if not oid:
                continue
            ta = _safe_pos_float(getattr(d, "m_dTradeAmount", 0.0), 0.0)
            if ta <= 0.0:
                dv = max(0, _safe_int(getattr(d, "m_nVolume", 0), 0))
                dp = _safe_pos_float(getattr(d, "m_dPrice", 0.0), 0.0)
                if dv > 0 and dp > 0.0:
                    ta = float(dv) * dp
            if ta > 0.0:
                deal_map[oid] = deal_map.get(oid, 0.0) + ta
    except Exception:
        pass
    return deal_map


def _resolve_buy_order_fill_amt(o, vt, c6, tag_filter, deal_cache, fallback_px=0.0):
    """按 TradeAmount -> vt*TradedPrice -> DEAL合同号累加 -> vt*LimitPrice/fallback 依次还原成交额"""
    ta = _safe_pos_float(getattr(o, "m_dTradeAmount", 0.0), 0.0)
    if ta > 0.0:
        return ta
    tp = _safe_pos_float(getattr(o, "m_dTradedPrice", 0.0), 0.0)
    if tp > 0.0:
        return float(vt) * tp
    oid = str(getattr(o, "m_strOrderSysID", "") or getattr(o, "m_strOrderID", "") or "").strip()
    if oid:
        if deal_cache.get("map") is None:
            deal_cache["map"] = _lookup_buy_deal_amt_by_oid(c6, tag_filter)
        d_amt = _safe_pos_float(deal_cache["map"].get(oid), 0.0)
        if d_amt > 0.0:
            return d_amt
    lpx_f = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0) or _safe_pos_float(fallback_px, 0.0)
    return float(vt) * lpx_f


def _inspect_buy_filled_progress(stock_code, tag_filter, fallback_px=0.0):
    """查询买单累计已成交股数/金额及全部终结oid, 返回 (ok, filled_shares, filled_amt, terminal_keys)"""
    c6 = _code6(stock_code)
    filled_shares = 0
    filled_amt = 0.0
    term_keys = []
    deal_cache = {"map": None}
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (False, 0, 0.0, [])
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if tag_filter and (tag_filter not in _order_remark(o)):
                continue
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status in (53, 54, 56, 57):
                term_keys.append(_order_key(o, idx))
            if status in (52, 53, 55, 56):
                vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
                if vt > 0:
                    filled_shares += vt
                    filled_amt += _resolve_buy_order_fill_amt(o, vt, c6, tag_filter, deal_cache, fallback_px)
        return (True, filled_shares, filled_amt, term_keys)
    except Exception as e:
        _log("ERR _inspect_buy_filled_progress: {0}".format(e))
        return (False, 0, 0.0, [])


def _inspect_live_buy_order_meta(stock_code, tag_filter):
    """查询在途未终结买单的 (commit_cash, limit_px, orig_shares), 用于重启接管"""
    c6 = _code6(stock_code)
    tot_cash = 0.0
    lim_px = 0.0
    orig_sh = 0
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (0.0, 0.0, 0)
        for o in orders:
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            if tag_filter and (tag_filter not in _order_remark(o)):
                continue
            if _safe_int(getattr(o, "m_nOrderStatus", -1), -1) not in _ACTIVE_OR_UNKNOWN_STATUSES:
                continue
            orig = max(0, _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
            traded = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
            rem = max(0, orig - traded)
            lpx = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0)
            if lpx > 0.0 and lim_px <= 0.0:
                lim_px = _round2(lpx)
            if orig > 0 and orig_sh <= 0:
                orig_sh = orig
            if rem > 0 and lpx > 0.0:
                tot_cash += _calc_order_commit_cash(rem, lpx)
    except Exception:
        return (0.0, 0.0, 0)
    return (tot_cash, lim_px, orig_sh)


def _inspect_live_buy_commit_cash(stock_code, tag_filter):
    """查询柜台现有在途未终结买单的预计占用资金(用于重启接管时对齐 basket_ref_avail)"""
    tot_cash, _lim_px, _orig_sh = _inspect_live_buy_order_meta(stock_code, tag_filter)
    return tot_cash


def _inspect_buy_restart_state(stock_code, tag_filter):
    """重启接管专用: 精确拆分已完成批次(53/56)与当前在途委托(含55部成/补追标记), 防止滚仓重算与57/chase错位"""
    c6 = _code6(stock_code)
    res = {
        "ok": False,
        "total_orders": 0,
        "stock_orders": 0,
        "prior_sh": 0,
        "prior_amt": 0.0,
        "prior_batch_cnt": 0,
        "term_keys": [],
        "live_partial_sh": 0,
        "live_partial_amt": 0.0,
        "live_rem_commit": 0.0,
        "live_rem_gross": 0.0,
        "live_lim_px": 0.0,
        "live_orig_sh": 0,
        "live_rem_sh": 0,
        "live_pre_0930": False,
        "has_chase_tag": False,
        "live_is_chase": False,
    }
    cnt_56_plain = 0
    cnt_53_plain = 0
    cnt_53_pre_ch = 0
    cnt_53_post_ch = 0
    cnt_ch_filled = 0
    seen_ch_ord = False
    deal_cache = {"map": None}
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return res
        res["ok"] = True
        res["total_orders"] = len(orders)
        matched_rows = []
        all_have_ts = True
        for idx, o in enumerate(orders):
            if _code6(getattr(o, "m_strInstrumentID", "")) != c6:
                continue
            rem_str = _order_remark(o)
            if tag_filter and (tag_filter not in rem_str):
                continue
            has_ts, ts_k = _parse_order_insert_ts(o)
            if not has_ts:
                all_have_ts = False
            matched_rows.append((ts_k, idx, o, rem_str, has_ts))
        res["stock_orders"] = len(matched_rows)
        if all_have_ts and len(matched_rows) > 1:
            matched_rows.sort(key=lambda it: (it[0], it[1]))
        for _ts_k, idx, o, rem_str, has_ts in matched_rows:
            is_ch_ord = (BUY_CHASE_TAG in rem_str)
            if is_ch_ord:
                res["has_chase_tag"] = True
                seen_ch_ord = True
            status = _safe_int(getattr(o, "m_nOrderStatus", -1), -1)
            if status in (53, 54, 56, 57):
                res["term_keys"].append(_order_key(o, idx))
            if status in (53, 56):
                vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
                if vt > 0:
                    res["prior_sh"] += vt
                    if is_ch_ord:
                        cnt_ch_filled += 1
                    elif status == 56:
                        cnt_56_plain += 1
                    else:
                        cnt_53_plain += 1
                        if seen_ch_ord:
                            cnt_53_post_ch += 1
                        else:
                            cnt_53_pre_ch += 1
                    res["prior_amt"] += _resolve_buy_order_fill_amt(o, vt, c6, tag_filter, deal_cache, 0.0)
            elif status in _ACTIVE_OR_UNKNOWN_STATUSES:
                if is_ch_ord:
                    res["live_is_chase"] = True
                else:
                    if (has_ts and _ts_k[1] < 34200) or ((not has_ts) and _hhmmss_int() < 93000):
                        res["live_pre_0930"] = True
                orig = max(0, _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
                vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
                rem = max(0, orig - vt)
                if rem > 0:
                    res["live_rem_sh"] += rem
                lpx = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0)
                if lpx > 0.0 and res["live_lim_px"] <= 0.0:
                    res["live_lim_px"] = _round2(lpx)
                if orig > 0 and res["live_orig_sh"] <= 0:
                    res["live_orig_sh"] = orig
                if vt > 0:
                    res["live_partial_sh"] += vt
                    res["live_partial_amt"] += _resolve_buy_order_fill_amt(o, vt, c6, tag_filter, deal_cache, 0.0)
                if rem > 0 and lpx > 0.0:
                    res["live_rem_commit"] += _calc_order_commit_cash(rem, lpx)
                    res["live_rem_gross"] += float(rem) * _round2(lpx)
        if res["has_chase_tag"]:
            ch_bat = 1 if cnt_ch_filled > 0 else 0
            pre_53_adj = max(0, cnt_53_pre_ch - 1) if (cnt_ch_filled > 0 or res["live_is_chase"]) else cnt_53_pre_ch
            res["prior_batch_cnt"] = cnt_56_plain + ch_bat + pre_53_adj + cnt_53_post_ch
        else:
            res["prior_batch_cnt"] = cnt_56_plain + cnt_53_plain
    except Exception as e:
        _log("ERR _inspect_buy_restart_state: {0}".format(e))
        res["ok"] = False
    return res


def _reset_buy_cash_freeze_state(slot):
    slot["cash_freeze_pending"] = False
    slot["pending_freeze_amt"] = 0.0
    slot["cash_freeze_lag_ticks"] = 0
    slot["cash_freeze_lag_start_dt"] = None


def _slot_batch_base_amt(sl):
    return _safe_nonneg_float(sl.get("swap_batch_amt_base"), 0.0) + (
        _safe_nonneg_float(sl.get("filled_amt_acc"), 0.0) if sl.get("chase_mode") else 0.0
    )


def _slot_cum_filled_amt(sl):
    return _safe_nonneg_float(sl.get("swap_filled_amt"), 0.0) + (
        _safe_nonneg_float(sl.get("filled_amt_acc"), 0.0) if sl.get("chase_mode") else 0.0
    )


def _reconcile_pre_filled_amt(slot, paid_amt):
    pf = _safe_nonneg_float(slot.get("pre_filled_amt"), 0.0)
    pa = _safe_nonneg_float(paid_amt, 0.0)
    rec = _safe_nonneg_float(slot.get("pre_filled_reconciled"), 0.0)
    inc = max(0.0, pa - rec)
    if pf > 0.0 and inc > 0.0:
        rem = pf - inc
        new_pf = 0.0 if rem <= 1e-6 else rem
        delta = pf - new_pf
        slot["pre_filled_amt"] = new_pf
        slot["pre_filled_reconciled"] = rec + delta
        if _G_STATE.get("basket_ref_avail", 0.0) > 0.0:
            _G_STATE["basket_ref_avail"] += delta


def _finalize_buy_slot_stop(slot, terminal_key="done", stock_code=None):
    base_c = _slot_batch_base_amt(slot)
    if (not DRY_RUN) and stock_code:
        ok_f, f_sh, f_amt, _tks_f = _inspect_buy_filled_progress(
            stock_code, BUY_TAG, _safe_pos_float(slot.get("pre_bury_px"), 0.0)
        )
        if ok_f and f_amt > base_c:
            base_c = f_amt
            if slot.get("chase_mode"):
                prev_sw_b = _safe_nonneg_float(slot.get("swap_batch_amt_base"), 0.0)
                slot["filled_amt_acc"] = max(
                    _safe_nonneg_float(slot.get("filled_amt_acc"), 0.0),
                    max(0.0, f_amt - prev_sw_b),
                )
            else:
                slot["swap_filled_amt"] = max(_safe_nonneg_float(slot.get("swap_filled_amt"), 0.0), f_amt)
                slot["swap_batch_amt_base"] = slot["swap_filled_amt"]
                slot["swap_filled_shares"] = max(int(slot.get("swap_filled_shares", 0)), int(f_sh))
                slot["swap_batch_filled_base"] = slot["swap_filled_shares"]
    _reconcile_pre_filled_amt(slot, base_c)
    slot["sent"] = False
    slot["chase_pending"] = False
    slot["order_error_pending"] = False
    slot["committed_cash"] = base_c
    slot["committed_cash_gross"] = base_c
    _reset_buy_cash_freeze_state(slot)
    slot[terminal_key] = True


def _slot_spent_gross_for_conservation(sl):
    base_f = _slot_cum_filled_amt(sl)
    cg = _safe_nonneg_float(sl.get("committed_cash_gross"), 0.0)
    if cg <= 0.0 and _safe_nonneg_float(sl.get("committed_cash"), 0.0) > 0.0:
        cg = _safe_nonneg_float(sl.get("committed_cash"), 0.0)
    if sl.get("cash_freeze_pending"):
        cg = max(base_f, cg - _safe_nonneg_float(sl.get("pending_freeze_amt"), 0.0))
    return max(base_f, cg)


def _slot_live_spent_gross(stock_code, sl):
    rst = _inspect_buy_restart_state(stock_code, BUY_TAG)
    if not rst["ok"]:
        return _slot_spent_gross_for_conservation(sl)
    if rst.get("stock_orders", 0) == 0 and (
        _safe_nonneg_float(sl.get("swap_filled_amt"), 0.0) > 0.0
        or (sl.get("chase_mode") and _safe_nonneg_float(sl.get("filled_amt_acc"), 0.0) > 0.0)
        or (sl.get("sent") and (not sl.get("cash_freeze_pending")) and (not sl.get("order_error_pending")))
    ):
        return _slot_spent_gross_for_conservation(sl)
    live_rem_g = rst["live_rem_gross"]
    if sl.get("cash_freeze_pending") and live_rem_g > 0.0:
        live_rem_g = max(0.0, live_rem_g - _safe_nonneg_float(sl.get("pending_freeze_amt"), 0.0))
    filled_part = max(rst["prior_amt"] + rst["live_partial_amt"], _slot_cum_filled_amt(sl))
    return filled_part + live_rem_g


def _total_swap_filled_and_committed(use_live_orders=False):
    """汇总当前换仓买单累计已成金额与实际已冻结金额(不含0.3%虚增缓冲与未冻结挂账)"""
    tot = 0.0
    if BUY_MODE == "BASKET":
        seen = {}
        for c in (BUY_BASKET or []):
            if c and (c not in seen):
                seen[c] = True
                sl = _get_buy_slot(c, is_basket=True)
                tot += _slot_live_spent_gross(c, sl) if use_live_orders else _slot_spent_gross_for_conservation(sl)
    elif BUY_CODE:
        sl = _get_buy_slot(BUY_CODE, is_basket=False)
        tot += _slot_live_spent_gross(BUY_CODE, sl) if use_live_orders else _slot_spent_gross_for_conservation(sl)
    return tot


def _calc_basket_frozen_breakdown_ex(codes):
    """拆分柜台活跃买单冻结及价格改善余量+逐单基线字典: 返回 (kn, other, kn_pi, other_pi, base_map, ok)"""
    c6_set = set()
    c6_to_code = {}
    for c in (codes or []):
        c6 = _code6(c)
        if c6:
            c6_set.add(c6)
            c6_to_code[c6] = c
    known_nonpending = 0.0
    other_orders = 0.0
    known_pi_slack = 0.0
    other_pi_slack = 0.0
    base_map = {}
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (0.0, 0.0, 0.0, 0.0, {}, False)
        for idx, o in enumerate(orders):
            if _safe_int(getattr(o, "m_nOrderStatus", -1), -1) not in _ACTIVE_OR_UNKNOWN_STATUSES:
                continue
            op = _safe_int(getattr(o, "m_nOpType", None), -1)
            rem_str = _order_remark(o)
            opt_name = str(getattr(o, "m_strOptName", "") or "")
            off = _safe_int(getattr(o, "m_nOffsetFlag", None), -1)
            d = _safe_int(getattr(o, "m_nDirection", None), -1)
            if (SELL_TAG in rem_str) or (TP_TAG in rem_str) or (op == 24) or (off == 49) or (d == 49) or ("卖" in opt_name):
                continue
            if not ((BUY_TAG in rem_str) or (op == 23) or ("买" in rem_str) or (off == 48) or (d == 48)):
                continue
            orig = max(0, _safe_int(getattr(o, "m_nVolumeTotalOriginal", 0), 0))
            vt = max(0, _safe_int(getattr(o, "m_nVolumeTraded", 0), 0))
            rem = max(0, orig - vt)
            lpx = _safe_pos_float(getattr(o, "m_dLimitPrice", 0.0), 0.0)
            if rem <= 0 or lpx <= 0.0:
                continue
            lpx2 = _round2(lpx)
            rem_amt = float(rem) * lpx2
            pi_amt = 0.0
            if vt > 0:
                ta = _safe_pos_float(getattr(o, "m_dTradeAmount", 0.0), 0.0)
                if ta > 0.0:
                    pi_amt = max(0.0, float(vt) * lpx2 - ta)
            c6 = _code6(getattr(o, "m_strInstrumentID", ""))
            okey = _order_key(o, idx)
            if (c6 in c6_set) and (BUY_TAG in rem_str):
                sl_b = _get_buy_slot(c6_to_code[c6], is_basket=True)
                if not sl_b.get("cash_freeze_pending"):
                    known_nonpending += rem_amt
                    known_pi_slack += pi_amt
                    base_map[okey] = base_map.get(okey, 0.0) + rem_amt
            else:
                other_orders += rem_amt
                other_pi_slack += pi_amt
                base_map[okey] = base_map.get(okey, 0.0) + rem_amt
        return (known_nonpending, other_orders, known_pi_slack, other_pi_slack, base_map, True)
    except Exception:
        return (0.0, 0.0, 0.0, 0.0, {}, False)


def _calc_basket_frozen_breakdown_detail(codes):
    """拆分柜台活跃买单冻结及价格改善余量: 返回 (已确认冻结腿额, 其他活跃买单额, 已确认腿PI余量, 其他腿PI余量, 查询是否成功)"""
    kn, ot, kpi, opi, _bm, ok = _calc_basket_frozen_breakdown_ex(codes)
    return (kn, ot, kpi, opi, ok)


def _calc_basket_frozen_breakdown(codes):
    """拆分柜台活跃买单冻结: 返回 (本篮子已确认冻结腿挂单额, 非本篮子其他活跃买单额, 查询是否成功)"""
    kn, ot, _kpi, _opi, ok = _calc_basket_frozen_breakdown_detail(codes)
    return (kn, ot, ok)


def _collect_live_buy_order_c6_map(c6_set):
    key_to_c6 = {}
    if not c6_set:
        return (key_to_c6, True)
    try:
        orders = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(orders, (list, tuple)):
            return (key_to_c6, False)
        for idx, o in enumerate(orders):
            if _safe_int(getattr(o, "m_nOrderStatus", -1), -1) not in _ACTIVE_OR_UNKNOWN_STATUSES:
                continue
            c6 = _code6(getattr(o, "m_strInstrumentID", ""))
            if (c6 in c6_set) and (BUY_TAG in _order_remark(o)):
                key_to_c6[_order_key(o, idx)] = c6
        return (key_to_c6, True)
    except Exception:
        return ({}, False)


def _collect_live_buy_order_keys_by_c6s(c6_set):
    key_to_c6, _ = _collect_live_buy_order_c6_map(c6_set)
    return set(key_to_c6.keys())


def _has_any_pending_freeze(codes):
    for c_p in codes:
        sl_p = _get_buy_slot(c_p, is_basket=True)
        if sl_p.get("cash_freeze_pending") and (not sl_p.get("done")) and (not sl_p.get("canceled")):
            return True
    return False


def _sum_pending_freeze_amt(codes):
    tot = 0.0
    for c_p in codes:
        sl_p = _get_buy_slot(c_p, is_basket=True)
        if sl_p.get("cash_freeze_pending") and (not sl_p.get("done")) and (not sl_p.get("canceled")):
            tot += _safe_nonneg_float(sl_p.get("pending_freeze_amt"), 0.0)
    return tot


def _reset_basket_opaque_shrink_state():
    _G_STATE["basket_opaque_shrink_ticks"] = 0
    _G_STATE["basket_opaque_shrink_dt"] = None
    _G_STATE["basket_opaque_shrink_max_rem"] = 0.0


def _commit_basket_frz_baseline(frozen_q, kn, ot, kpi, opi, bmap, clear_catchup=False):
    _G_STATE["basket_opaque_ext_frozen"] = max(0.0, frozen_q - kn - ot)
    _G_STATE["basket_frz_ref_base"] = kn + ot
    _G_STATE["basket_frz_ref_base_map"] = dict(bmap)
    _G_STATE["basket_frz_ref_pi"] = kpi + opi
    _G_STATE["basket_last_new_pi"] = 0.0
    _G_STATE["basket_pi_false_streak"] = 0
    _reset_basket_opaque_shrink_state()
    if clear_catchup:
        _G_STATE["basket_frz_catchup_c6s"] = set()


def _sync_basket_frz_baseline_after_clear(codes, frozen_q_snap, prev_base_map, prev_kpi, only_c6_set=None, require_frz_catchup=False):
    if DRY_RUN or (frozen_q_snap is None):
        return False
    still_pend_frz = _has_any_pending_freeze(codes)
    kn_c, ot_c, kpi_c, opi_c, bmap_c, brk_ok_c = _calc_basket_frozen_breakdown_ex(codes)
    if not brk_ok_c:
        return False
    opaque_prev = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
    if require_frz_catchup and frozen_q_snap + 1.0 < (kn_c + ot_c + opaque_prev):
        return False
    if (only_c6_set is None) and (not still_pend_frz):
        _commit_basket_frz_baseline(frozen_q_snap, kn_c, ot_c, kpi_c, opi_c, bmap_c, clear_catchup=False)
        return True
    if only_c6_set is not None:
        allowed_map_c, allowed_ok_c = _collect_live_buy_order_c6_map(only_c6_set)
        if not allowed_ok_c:
            return False
        allowed_keys = set(allowed_map_c.keys())
    else:
        allowed_keys = None
    ref_map_c = _G_STATE.get("basket_frz_ref_base_map")
    if isinstance(ref_map_c, dict):
        added_base = 0.0
        for ok_c, amt_c in bmap_c.items():
            if (allowed_keys is not None) and (ok_c not in allowed_keys):
                continue
            if ok_c not in prev_base_map:
                prev_c = _safe_nonneg_float(ref_map_c.get(ok_c), 0.0)
                if amt_c > prev_c:
                    added_base += (amt_c - prev_c)
                    ref_map_c[ok_c] = amt_c
        if added_base > 0.0:
            _G_STATE["basket_frz_ref_base"] = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_base"), 0.0) + added_base
    if kpi_c > prev_kpi:
        _G_STATE["basket_frz_ref_pi"] = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_pi"), 0.0) + (kpi_c - prev_kpi)
    return True


def _has_linked_bo_sell_started():
    for sc in _get_all_sell_codes():
        sl = _get_sell_slot(sc, is_basket=(sc != SELL_CODE))
        if sl.get("linked_bo_armed") or sl.get("sell_active") or sl.get("sell_done"):
            return True
    return False


def _evaluate_swap_gate(ContextInfo, hhmmss=93000, target_code=None):
    """P1.4+P2.4+v2.4 边卖边买门禁, 返回 (gate_open, fully_cleared, rolling_active)"""
    sell_codes = _get_all_sell_codes()
    if not sell_codes:
        return (True, True, False)

    if (not DRY_RUN) and (not _is_account_online(ContextInfo)):
        _G_STATE["swap_zero_streak"] = 0
        _G_STATE["swap_cleared_ts"] = 0
        if not _G_STATE.get("swap_offline_warned"):
            _G_STATE["swap_offline_warned"] = True
            _log("WARN 换仓门禁检测到账户断线/未在线(ACCOUNT为空或未命中{0}), 暂缓买入新单".format(ACCOUNT_ID))
        return (False, False, False)
    _G_STATE["swap_offline_warned"] = False

    rem_list = []
    ticks = None
    curr_est = 0.0
    swap_peaks = _G_STATE.setdefault("swap_peak_pos", {})
    for code in sell_codes:
        tot_old, can_old, pos_ok = _get_pos_volumes_safe(code)
        if not pos_ok:
            _G_STATE["swap_zero_streak"] = 0
            _G_STATE["swap_cleared_ts"] = 0
            return (False, False, False)
        if tot_old > 0 or can_old > 0:
            _G_STATE["swap_saw_old_pos"] = True
            if tot_old > int(swap_peaks.get(code, 0)):
                swap_peaks[code] = tot_old
            bmap = _G_STATE.setdefault("swap_base_sold_vol", {})
            amap = _G_STATE.setdefault("swap_base_sold_amt", {})
            if (not DRY_RUN) and (code in bmap) and (bmap[code] is None):
                sv_sw, sa_sw, sv_sw_ok = _get_sold_progress_safe(code)
                if sv_sw_ok:
                    bmap[code] = sv_sw
                    amap[code] = sa_sw
            rem_list.append("{0}:{1}".format(code, tot_old))
            if ticks is None:
                ticks = _get_ticks_safe(ContextInfo, sell_codes)
            tk = _get_tick_dict(ticks, code)
            if tk and (not _is_tick_fresh_today(tk, TRADE_DATE)):
                tk = None
            tk = tk or {}
            px = (
                _safe_pos_float(tk.get("lastPrice"), 0.0)
                or _safe_pos_float(tk.get("open"), 0.0)
                or _safe_pos_float(tk.get("lastClose"), 0.0)
            )
            if px > 0.0:
                curr_est += tot_old * px
    if curr_est > _G_STATE["swap_old_est_proceeds"]:
        _G_STATE["swap_old_est_proceeds"] = curr_est

    if rem_list:
        _G_STATE["swap_zero_streak"] = 0
        _G_STATE["swap_cleared_ts"] = 0
        warn_pct_chk = _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0)
        linked_bo_mode = (BUY_MODE == "BREAKOUT" and warn_pct_chk >= 0.0)
        if linked_bo_mode and (not _has_linked_bo_sell_started()):
            if not _G_STATE.get("linked_bo_wait_logged"):
                _G_STATE["linked_bo_wait_logged"] = True
                _log("[BREAKOUT联动待机] 老仓 [{0}] 维持原守卫, 等待新票接近触发价(<={1:.1f}%)后再联动换仓".format(
                    ", ".join(rem_list), warn_pct_chk))
            return (False, False, False)
        tail_1454_swap_mode = (BUY_MODE == "TAIL_DIRECT" and SELL_1455_MODE == "FORCE_1454_SWAP")
        if tail_1454_swap_mode and (not _G_STATE.get("swap_prior_sold_today")):
            ss_t = _G_STATE.get("sell_single") or {}
            if (not ss_t.get("sell_done")) and (not ss_t.get("sell_active")):
                return (False, False, False)
        if BUY_SWAP_INCREMENTAL and hhmmss >= 93000:
            sell_c6s = _get_sell_c6_set()
            if target_code and (_code6(target_code) in sell_c6s):
                if not _G_STATE.get("overlap_warned"):
                    _G_STATE["overlap_warned"] = True
                    _log("同股重叠硬禁令({0}): 严禁边卖边买, 必须等旧仓归零: [{1}]".format(
                        target_code, ", ".join(rem_list)))
                return (False, False, False)
            if linked_bo_mode and (not _G_STATE.get("linked_bo_rolling_logged")):
                _G_STATE["linked_bo_rolling_logged"] = True
                _log("[SWAP_MS] BREAKOUT条件联动已激活, 放行边卖边买滚动扫入: {0}".format(target_code or BUY_CODE))
                _append_swap_ms_log({
                    "event": "linked_bo_rolling_open",
                    "code": str(target_code or BUY_CODE or ""),
                    "order_id": "",
                    "traded_vol": 0,
                    "traded_px": 0.0,
                    "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
                    "delta_ms": _swap_delta_ms(_G_STATE),
                    "dry_run": DRY_RUN,
                })
            return (True, False, True)
        if not _G_STATE["wait_swap_logged"]:
            _G_STATE["wait_swap_logged"] = True
            _log("无缝换仓等待中: 旧仓尚余 [{0}] 未清零, 暂缓买入新单".format(", ".join(rem_list)))
        return (False, False, False)

    if DRY_RUN:
        return (True, True, False)

    _G_STATE["swap_zero_streak"] = int(_G_STATE.get("swap_zero_streak", 0)) + 1
    all_deal_covered = False
    actual_sold_amt_delta = 0.0
    if _G_STATE["swap_saw_old_pos"]:
        base_map = _G_STATE.get("swap_base_sold_vol", {})
        amt_base_map = _G_STATE.get("swap_base_sold_amt", {})
        has_peak = False
        ok_all = True
        for c in sell_codes:
            pk = int(swap_peaks.get(c, 0))
            if pk > 0:
                has_peak = True
                raw_bv = base_map.get(c, 0)
                if raw_bv is None:
                    ok_all = False
                    continue
                sv, sa, q_ok = _get_sold_progress_safe(c)
                if not q_ok:
                    ok_all = False
                    continue
                raw_ba = amt_base_map.get(c, 0.0)
                if raw_ba is not None:
                    actual_sold_amt_delta += max(0.0, sa - _safe_nonneg_float(raw_ba, 0.0))
                if (sv - int(raw_bv)) < pk:
                    ok_all = False
        if has_peak and ok_all:
            all_deal_covered = True

    sell_c6s_chk = _get_sell_c6_set()
    has_overlap_chk = False
    if target_code is not None:
        has_overlap_chk = (_code6(target_code) in sell_c6s_chk)
    elif BUY_MODE == "BASKET":
        for bc_chk in (BUY_BASKET or []):
            if bc_chk and (_code6(bc_chk) in sell_c6s_chk):
                bsl_chk = _get_buy_slot(bc_chk, is_basket=True)
                if (not bsl_chk["done"]) and (not bsl_chk["canceled"]):
                    has_overlap_chk = True
                    break
    req_zero_streak = 3 if has_overlap_chk else 2
    if (not all_deal_covered) and _G_STATE["swap_zero_streak"] < req_zero_streak:
        if _G_STATE["swap_zero_streak"] == 1:
            _log("WARN 换仓门禁旧仓首帧归零(连续1/{0}次在线确认中, 防闪断单帧误放行)".format(req_zero_streak))
        return (False, False, False)

    if not _G_STATE["swap_saw_old_pos"]:
        return (True, True, False)

    now_s = _trading_now_sec()
    if _G_STATE["swap_cleared_ts"] == 0:
        _G_STATE["swap_cleared_ts"] = now_s

    avail = _get_avail_cash()
    spent_total = _total_swap_filled_and_committed(use_live_orders=(not DRY_RUN) and BUY_SWAP_INCREMENTAL)
    base_pool_expect = (
        _G_STATE["init_avail_cash"]
        + _safe_nonneg_float(_G_STATE.get("init_prior_bought_amt"), 0.0)
        + _safe_nonneg_float(_G_STATE.get("init_live_buy_commit"), 0.0)
    )
    exp_est = base_pool_expect + 0.80 * _G_STATE["swap_old_est_proceeds"]
    exp_act = base_pool_expect + 0.99 * actual_sold_amt_delta
    expected = exp_act if (all_deal_covered and actual_sold_amt_delta > 0.0) else max(exp_est, exp_act)
    cash_arrived = ((_G_STATE["swap_old_est_proceeds"] > 0.0) or (actual_sold_amt_delta > 0.0)) and ((avail + spent_total) >= expected)
    need_wait_limit = 20 if expected > (base_pool_expect + 1000.0) else 2
    buf_elapsed = _elapsed_sec_safe(_G_STATE, "swap_cleared_ts", now_s) >= need_wait_limit
    if cash_arrived or buf_elapsed:
        return (True, True, False)

    if not _G_STATE["swap_cash_wait_logged"]:
        _G_STATE["swap_cash_wait_logged"] = True
        _log("旧仓刚归零, 等待卖出资金回笼确认(当前+已买={0:.2f}, 预期>={1:.2f}或{2}秒缓冲)".format(
            avail + spent_total, expected, need_wait_limit))
    return (False, False, False)


def _has_any_remaining_old_pos():
    if (not DRY_RUN) and (not _is_account_online(None)):
        return True
    for code in _get_all_sell_codes():
        tot_old, can_old, pos_ok = _get_pos_volumes_safe(code)
        if (not pos_ok) or tot_old > 0 or can_old > 0:
            return True
    return False


def _is_swap_cleared_and_settled(ContextInfo):
    ok, cleared, _ = _evaluate_swap_gate(ContextInfo, _hhmmss_int(), None)
    return ok and cleared


def _is_slot_rolling_eligible(stock_code, slot=None):
    has_saw = bool(_G_STATE.get("swap_saw_old_pos")) or bool(_G_STATE.get("swap_prior_sold_today"))
    if slot is not None and slot.get("swap_in_progress"):
        has_saw = True
    return (
        BUY_SWAP_INCREMENTAL
        and (BUY_MODE != "TAIL_DIRECT" or SELL_1455_MODE == "FORCE_1454_SWAP")
        and bool(_get_all_sell_codes())
        and has_saw
        and (_code6(stock_code) not in _get_sell_c6_set())
    )


def _clear_buy_batch_runtime(slot, reset_retry=False):
    slot["sent"] = False
    slot["pre_buried"] = False
    slot["chase_mode"] = False
    slot["chase_pending"] = False
    slot["chase_rem_fixed"] = 0
    slot["chase_rem_budget"] = 0.0
    slot["filled_amt_acc"] = 0.0
    slot["pre_chase_filled"] = 0
    if reset_retry:
        slot["retry_cnt"] = 0
        slot["skip_warned"] = False
        slot["retry_thaw_need"] = 0.0
        slot["retry_thaw_ts"] = 0


def _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=False):
    """处理买单成交通知: 普通模式置 done=True; 边卖边买模式累计成交并在旧仓未清/有尾款时解锁下一批"""
    slot["order_error_pending"] = False
    _reset_buy_cash_freeze_state(slot)
    if DRY_RUN and (not _is_slot_rolling_eligible(stock_code, slot)):
        slot["done"] = True
        return

    ok_p, filled_sh, filled_amt, term_keys = _inspect_buy_filled_progress(
        stock_code, BUY_TAG, slot["pre_bury_px"])
    if not ok_p:
        return
    if not _is_slot_rolling_eligible(stock_code, slot):
        for k in term_keys:
            slot["handled_oids"][k] = True
        act_amt = max(filled_amt, _slot_batch_base_amt(slot))
        if filled_sh > 0 or act_amt > 0.0:
            _reconcile_pre_filled_amt(slot, act_amt)
            slot["committed_cash"] = act_amt
            slot["committed_cash_gross"] = act_amt
        slot["done"] = True
        return
    prev_base_sh = int(slot.get("swap_batch_filled_base", 0))
    cum_sh = max(filled_sh, tot_new)
    cum_amt = filled_amt
    if tot_new > filled_sh:
        cum_amt += float(tot_new - filled_sh) * _safe_pos_float(slot["pre_bury_px"], 0.0)
    for k in term_keys:
        slot["handled_oids"][k] = True

    if cum_sh > prev_base_sh:
        slot["swap_batch_cnt"] = int(slot.get("swap_batch_cnt", 0)) + 1
        slot["swap_filled_shares"] = cum_sh
        slot["swap_filled_amt"] = cum_amt
        slot["swap_batch_filled_base"] = cum_sh
        slot["swap_batch_amt_base"] = cum_amt
        slot["committed_cash"] = cum_amt
        slot["committed_cash_gross"] = cum_amt
        slot["swap_last_batch_ts"] = now_tsec
    elif slot.get("chase_mode") and _safe_nonneg_float(slot.get("filled_amt_acc"), 0.0) > 0.0:
        fold_amt = max(_safe_nonneg_float(slot.get("swap_filled_amt"), 0.0), _slot_batch_base_amt(slot))
        slot["swap_filled_amt"] = fold_amt
        slot["swap_batch_amt_base"] = fold_amt
        slot["committed_cash"] = fold_amt
        slot["committed_cash_gross"] = fold_amt

    if (not is_basket) and BUY_FIXED_SHARES > 0 and cum_sh >= int(BUY_FIXED_SHARES):
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        _log("边卖边买已买满指定股数 {0}股, 停止滚动加仓: {1}".format(cum_sh, stock_code))
        return

    if BUY_MAX_CASH > 0.0 and cum_amt >= BUY_MAX_CASH - 1.0:
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        _log("边卖边买已买满上限BUY_MAX_CASH={0:.2f}, 停止滚动加仓: {1}".format(BUY_MAX_CASH, stock_code))
        return

    if int(slot.get("swap_batch_cnt", 0)) >= 8:
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        _log("边卖边买已达单日最大8批上限, 停止滚动加仓: {0}".format(stock_code))
        return

    if not slot.get("swap_in_progress") and (not _has_any_remaining_old_pos()) and int(slot.get("swap_batch_cnt", 0)) <= 1:
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        return

    if _has_any_remaining_old_pos():
        _clear_buy_batch_runtime(slot, reset_retry=True)
        slot["swap_in_progress"] = True
        _log("[SWAP_MS] 滚动第{0}批买入已成({1}股/{2:.2f}元), 旧仓尚未清零, 等待下笔回笼资金继续追加: {3}".format(
            slot["swap_batch_cnt"], cum_sh, cum_amt, stock_code))
        _append_swap_ms_log({
            "event": "swap_batch_filled",
            "code": stock_code,
            "order_id": "batch_{0}".format(slot["swap_batch_cnt"]),
            "traded_vol": cum_sh,
            "traded_px": (cum_amt / float(cum_sh)) if cum_sh > 0 else 0.0,
            "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
            "delta_ms": _swap_delta_ms(_G_STATE),
            "dry_run": DRY_RUN,
        })
        return

    if slot.get("swap_final_sent"):
        _clear_buy_batch_runtime(slot)
        slot["done"] = True
        _log("[SWAP_MS] 边卖边买旧仓清零尾款收尾完成(累计{0}股/{1:.2f}元): {2}".format(
            cum_sh, cum_amt, stock_code))
        _append_swap_ms_log({
            "event": "swap_final_done",
            "code": stock_code,
            "order_id": "batch_{0}".format(slot["swap_batch_cnt"]),
            "traded_vol": cum_sh,
            "traded_px": (cum_amt / float(cum_sh)) if cum_sh > 0 else 0.0,
            "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
            "delta_ms": _swap_delta_ms(_G_STATE),
            "dry_run": DRY_RUN,
        })
        return

    _clear_buy_batch_runtime(slot, reset_retry=True)
    slot["swap_in_progress"] = True
    _log("[SWAP_MS] 滚动第{0}批已成({1}股/{2:.2f}元), 交由换仓结算门禁核查尾款收尾: {3}".format(
        slot["swap_batch_cnt"], cum_sh, cum_amt, stock_code))
    _append_swap_ms_log({
        "event": "swap_settle_check",
        "code": stock_code,
        "order_id": "batch_{0}".format(slot["swap_batch_cnt"]),
        "traded_vol": cum_sh,
        "traded_px": (cum_amt / float(cum_sh)) if cum_sh > 0 else 0.0,
        "available": _safe_nonneg_float(_G_STATE.get("last_avail_cash"), 0.0),
        "delta_ms": _swap_delta_ms(_G_STATE),
        "dry_run": DRY_RUN,
    })

# --- [04_sell_guard.py] ---
def _check_true_yang_exempt(strategy, open_px, last_px, pre_close):
    submode = SELL_1455_YANG_SUBMODE
    if submode == "AUTO":
        if strategy == "s_high":
            submode = "PURE_YANG"
        elif strategy == "s_1to2" and SELL_1455_YANG_MIN_PCT > 0.0:
            submode = "PCT_ONLY"
        else:
            submode = "BOARD_YANG"

    if submode == "PURE_YANG":
        return (open_px > 0.0) and (last_px > open_px)
    if submode == "PCT_ONLY":
        if pre_close <= 0.0:
            return (open_px > 0.0) and (last_px > open_px)
        pct = SELL_1455_YANG_MIN_PCT if SELL_1455_YANG_MIN_PCT > 0.0 else 2.0
        min_px = _round2(pre_close * (1.0 + pct / 100.0))
        return last_px >= min_px
    min_px = _round2(pre_close * (1.0 + SELL_1455_YANG_MIN_PCT / 100.0)) if pre_close > 0.0 else 0.0
    return (open_px > 0.0) and (last_px > open_px) and (last_px >= min_px)


def _dry_sell_shares(stock_code, tot, can_sell):
    if can_sell > 0:
        return (can_sell, False)
    if tot > 0:
        return (0, False)
    sim = 200 if _is_star_market(stock_code) else 100
    return (sim, True)


def _record_sell_pos_seen(slot, tot):
    slot["saw_pos"] = True
    slot["peak_pos"] = max(int(slot.get("peak_pos", 0)), tot)
    slot["zero_pos_streak"] = 0
    slot["offline_warned"] = False


def _sync_sell_slot_pos_and_base(slot, code, tot_pos):
    _record_sell_pos_seen(slot, tot_pos)
    if slot.get("base_sold_vol") is None:
        sv, sv_ok = _get_sold_vol_safe(code)
        if sv_ok:
            slot["base_sold_vol"] = sv


def _mark_sell_closing_hold(slot, log_msg):
    slot["sell_active"] = True
    slot["sell_done"] = True
    slot["sell_attempts"] = 99
    if not slot["closing_nocancel_logged"]:
        slot["closing_nocancel_logged"] = True
        _log(log_msg)


def _check_closing_orders_flags(stock_code, include_sell=True):
    has_tp_hold, ok_tp1 = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_HOLD_STATUSES)
    has_sl_hold, ok_sl1 = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CLOSING_HOLD_STATUSES) if include_sell else (False, True)
    has_tp_tr, ok_tp2 = _has_order_with_statuses_safe(stock_code, TP_TAG, _CLOSING_TRANSIT_STATUSES)
    has_sl_tr, ok_sl2 = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CLOSING_TRANSIT_STATUSES) if include_sell else (False, True)
    ok_all = ok_tp1 and ok_sl1 and ok_tp2 and ok_sl2
    return (ok_all, has_tp_hold, has_sl_hold, has_tp_tr, has_sl_tr)


def _open_sell_ready_hhmmss():
    if str(SELL_OPEN_INIT_LEVEL or "").strip().lower() == "prebury":
        return 92530
    delay_s = max(0, min(180, _safe_int(SELL_OPEN_DELAY_SEC, 3)))
    tot_s = 9 * 3600 + 30 * 60 + delay_s
    return int((tot_s // 3600) * 10000 + ((tot_s % 3600) // 60) * 100 + (tot_s % 60))


def _open_sell_uptrend_cap_hhmmss():
    max_s = max(0, min(180, _safe_int(SELL_OPEN_UPTREND_MAX_SEC, 0)))
    if max_s <= 0:
        return 0
    tot_s = 9 * 3600 + 30 * 60 + max_s
    return int((tot_s // 3600) * 10000 + ((tot_s % 3600) // 60) * 100 + (tot_s % 60))


def _extract_eff_bid1(tk, fallback_px=0.0):
    if isinstance(tk, dict):
        bp = tk.get("bidPrice")
        if isinstance(bp, (list, tuple)) and len(bp) > 0:
            b1 = _safe_pos_float(bp[0], 0.0)
            if b1 > 0.0:
                return b1
        lp = _safe_pos_float(tk.get("lastPrice"), 0.0)
        if lp > 0.0:
            return lp
    return _safe_pos_float(fallback_px, 0.0)


def _record_open_sell_baseline_bid1(slot, tk, open_px, hhmmss, ready_hms):
    if 93000 <= hhmmss < ready_hms and _safe_pos_float(slot.get("uptrend_base_bid1"), 0.0) <= 0.0:
        b1 = _extract_eff_bid1(tk, open_px)
        if b1 > 0.0:
            slot["uptrend_base_bid1"] = b1


def _eval_open_sell_uptrend_gate(slot, stock_code, tk, open_px, dt_floor, eff_zt, hhmmss, open_lvl):
    """V25.4 开盘 bid1 3s上行续持拐头卖状态机: 返回 (是否放行立即卖, 备注)"""
    max_s = max(0, min(180, _safe_int(SELL_OPEN_UPTREND_MAX_SEC, 0)))
    delay_s = max(0, min(180, _safe_int(SELL_OPEN_DELAY_SEC, 3)))
    if max_s <= 0 or max_s <= delay_s or open_lvl == "prebury" or hhmmss >= 93500:
        slot["uptrend_holding"] = False
        return (True, "")
    if _is_sealed_dt(tk, dt_floor):
        slot["uptrend_holding"] = False
        return (True, "")
    if eff_zt > 0.0 and _is_sealed_zt(tk, eff_zt):
        was_hold = bool(slot.get("uptrend_holding"))
        slot["uptrend_holding"] = False
        if was_hold:
            _log("[V25.4封涨停兑现] {0} {1:06d} 续持期间已封涨停 {2:.2f}, 立即按 {3} 兑现".format(
                stock_code, hhmmss, eff_zt, open_lvl))
            return (True, "封涨停即兑现")
        return (True, "")
    cap_hms = _open_sell_uptrend_cap_hhmmss()
    if cap_hms > 0 and hhmmss >= cap_hms:
        if slot.get("uptrend_holding"):
            slot["uptrend_holding"] = False
            _log("[V25.4上行触顶强卖] {0} {1:06d} 达到续持上限 {2}s, 立即按 {3} 卖出".format(
                stock_code, hhmmss, max_s, open_lvl))
            return (True, "上行续持满{0}s".format(max_s))
        return (True, "")
    cur_b1 = _extract_eff_bid1(tk, open_px)
    if cur_b1 <= 0.0:
        slot["uptrend_holding"] = False
        return (True, "")
    now_tsec = _trading_now_sec()
    if (not slot.get("uptrend_holding")) and int(slot.get("uptrend_last_sample_ts", 0)) == 0:
        ref_b1 = _safe_pos_float(slot.get("uptrend_base_bid1"), 0.0)
        if ref_b1 <= 0.0:
            ref_b1 = _safe_pos_float(open_px, 0.0)
        if ref_b1 > 0.0 and cur_b1 > ref_b1 + 1e-6:
            slot["uptrend_holding"] = True
            slot["uptrend_last_bid1"] = cur_b1
            slot["uptrend_last_sample_ts"] = now_tsec
            if not slot.get("uptrend_hold_logged"):
                slot["uptrend_hold_logged"] = True
                _log("[V25.4上行续持] {0} {1:06d} bid1={2:.2f}>{3:.2f} 3s上行暂缓卖(上限{4}s)".format(
                    stock_code, hhmmss, cur_b1, ref_b1, max_s))
            return (False, "")
        return (True, "")
    if slot.get("uptrend_holding"):
        prev_b1 = _safe_pos_float(slot.get("uptrend_last_bid1"), 0.0)
        if prev_b1 > 0.0 and cur_b1 < prev_b1 - 1e-6:
            slot["uptrend_holding"] = False
            _log("[V25.4拐头触发卖] {0} {1:06d} bid1={2:.2f}<前3s={3:.2f} 立即按 {4} 卖出".format(
                stock_code, hhmmss, cur_b1, prev_b1, open_lvl))
            return (True, "bid1拐头{0:.2f}<{1:.2f}".format(cur_b1, prev_b1))
        if _elapsed_sec_safe(slot, "uptrend_last_sample_ts", now_tsec) >= 3:
            slot["uptrend_last_bid1"] = cur_b1
            slot["uptrend_last_sample_ts"] = now_tsec
        return (False, "")
    return (True, "")


def _get_sell_ladder(init_lvl):
    lv = str(init_lvl or "bid2").strip().lower()
    if lv == "prebury":
        return ("prebury", "bid5", "cage_floor")
    if lv == "bid1":
        return ("bid1", "bid2", "bid5", "cage_floor")
    if lv == "bid2":
        return ("bid2", "bid5", "cage_floor")
    if lv == "bid3":
        return ("bid3", "bid5", "cage_floor")
    if lv == "bid5":
        return ("bid5", "cage_floor")
    return ("cage_floor",)


def _is_sell_hard_floor_due(slot, now_tsec):
    hf_sec = max(0, _safe_int(SELL_HARD_FLOOR_SEC, 12))
    return (
        bool(slot.get("sell_is_urgent"))
        and hf_sec > 0
        and int(slot.get("sell_trigger_ts", 0)) > 0
        and (not slot.get("sell_hard_floor_used"))
        and (_elapsed_sec_safe(slot, "sell_trigger_ts", now_tsec) >= hf_sec)
    )


def _resolve_sell_rung_level(slot, hhmmss, now_tsec, next_step=False):
    if hhmmss >= 145700:
        return ("cage_floor", 0, False)
    init_lvl = str(slot.get("sell_init_level") or SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
    ladder = _get_sell_ladder(init_lvl)
    cur_idx = max(0, _safe_int(slot.get("sell_rung_idx"), 0))
    idx = min(len(ladder) - 1, cur_idx + 1) if next_step else min(len(ladder) - 1, cur_idx)
    if _is_sell_hard_floor_due(slot, now_tsec):
        return ("cage_floor", len(ladder) - 1, True)
    lvl = ladder[idx]
    if lvl == "prebury" and hhmmss >= 93000:
        lvl = "bid5" if next_step else "bid2"
    return (lvl, idx, False)


def _check_sell_slippage_once(slot, stock_code):
    if DRY_RUN or slot.get("slippage_checked"):
        return
    ref_px = _safe_pos_float(slot.get("sell_trigger_ref_px"), 0.0)
    if ref_px <= 0.0:
        return
    sv, sa, q_ok = _get_sold_progress_safe(stock_code)
    if not q_ok:
        return
    base_v = int(slot.get("base_sold_vol") or 0)
    base_a = _safe_nonneg_float((_G_STATE.get("swap_base_sold_amt") or {}).get(stock_code), 0.0)
    dv = sv - base_v
    da = max(0.0, sa - base_a)
    if dv > 0 and da > 0.0:
        slot["slippage_checked"] = True
        _check_and_log_fill_slippage(False, stock_code, da / float(dv), ref_px, "开盘/触发参考价")


def _pre_or_live_sell_px(tk, bench_px, dt_floor, pre_close, hhmmss, level="bid2", zt_px=0.0):
    if hhmmss < 93000:
        return _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=zt_px)
    return _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level=level, zt_px=zt_px)


def _adopt_live_sell_slot(slot, stock_code, reason, log_adopted=False):
    has_sl_rec, ok_sl_rec = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    if not ok_sl_rec:
        return False
    if has_sl_rec:
        slot["sell_active"] = True
        if slot["sell_attempts"] == 0:
            slot["sell_attempts"] = 1
        if slot["sell_last_ts"] == 0:
            slot["sell_last_ts"] = _trading_now_sec()
        if int(slot.get("sell_trigger_ts", 0)) == 0:
            slot["sell_trigger_ts"] = max(_trading_now_sec(), 9 * 3600 + 30 * 60)
        if not slot.get("sell_init_level"):
            slot["sell_init_level"] = str(SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
        if not slot.get("sell_is_urgent"):
            slot["sell_is_urgent"] = bool(
                SELL_0925_CUT_BELOW >= 9000.0
                or _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0
                or SELL_1455_MODE == "FORCE_1454_SWAP"
                or _hhmmss_int() < 93500
            )
        if not slot["sell_reason"]:
            slot["sell_reason"] = reason
        if log_adopted:
            _log("重启恢复在途卖单监控: {0}".format(stock_code))
    return True


def _cancel_pre_tp_on_close_force_dt(ContextInfo, slot, stock_code, hhmmss):
    """P1#3: 14:55-14:56:59 CLOSE_FORCE 遇跌停锁定先撤高挂止盈单 TP_TAG, 确保 14:57 前解冻"""
    if hhmmss >= 145700 or slot.get("pre_tp_canceled"):
        return
    if (not DRY_RUN) and (not slot.get("pre_tp_sent")):
        has_tp_dt, ok_tp_dt = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_tp_dt) or (not has_tp_dt):
            return
        slot["pre_tp_sent"] = True
    if not slot.get("pre_tp_sent"):
        return
    if DRY_RUN:
        c = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
        if c == 0:
            _log("[DRY_RUN演练撤单] {0} 模拟撤销预挂止盈单 TP_TAG".format(stock_code))
            c = 1
        slot["pre_tp_canceled"] = True
        _log("14:55 CLOSE_FORCE 遇跌停先撤高挂止盈单 TP_TAG(撤{0}笔), 确保14:57前解冻: {1}".format(c, stock_code))
        return
    has_tp_act, ok_tp_act = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    if not ok_tp_act:
        return
    if not has_tp_act:
        slot["pre_tp_canceled"] = True
        return
    c = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
    if c > 0:
        slot["pre_tp_canceled"] = True
        _log("14:55 CLOSE_FORCE 遇跌停先撤高挂止盈单 TP_TAG(撤{0}笔), 确保14:57前解冻: {1}".format(c, stock_code))
        return
    has_tp_51, ok_tp_51 = _has_order_with_statuses_safe(stock_code, TP_TAG, (51,))
    has_tp_oth, ok_tp_oth = _has_order_with_statuses_safe(stock_code, TP_TAG, (48, 49, 50, 55, 255))
    if ok_tp_51 and ok_tp_oth and has_tp_51 and (not has_tp_oth):
        slot["pre_tp_canceled"] = True


def _trigger_sell_chase_slot(ContextInfo, slot, stock_code, tk, dt_floor, reason, px_override=None, pre_close=0.0, init_level=None, is_urgent=False, eff_zt=0.0):
    """激活卖出并自带 57废单次秒重发 + V25.3阶梯追卖 + 封死跌停DtDefer + 14:57禁撤保护"""
    hhmmss = _hhmmss_int()
    eff_init = str(init_level or ("bid1" if hhmmss >= 93500 else (SELL_OPEN_INIT_LEVEL or "bid2"))).strip().lower()
    if not slot.get("sell_init_level"):
        slot["sell_init_level"] = eff_init
    if is_urgent:
        slot["sell_is_urgent"] = True
    if int(slot.get("sell_trigger_ts", 0)) == 0:
        slot["sell_trigger_ts"] = max(_trading_now_sec(), 9 * 3600 + 30 * 60)
    if _safe_pos_float(slot.get("sell_trigger_ref_px"), 0.0) <= 0.0 and isinstance(tk, dict):
        op_r = _safe_pos_float(tk.get("open"), 0.0)
        lp_r = _safe_pos_float(tk.get("lastPrice"), 0.0)
        slot["sell_trigger_ref_px"] = op_r if (hhmmss < 93500 and op_r > 0.0) else (lp_r or op_r)
    if _is_sealed_dt(tk, dt_floor):
        if SELL_1455_MODE == "CLOSE_FORCE" and 145500 <= hhmmss < 145700 and (stock_code == SELL_CODE):
            _cancel_pre_tp_on_close_force_dt(ContextInfo, slot, stock_code, hhmmss)
        if not slot["sell_active"]:
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            _log("一字/封死跌停暂缓卖单(DtDefer顺延): {0} ({1})".format(stock_code, reason))
        return

    if (not DRY_RUN) and (not slot["pre_tp_sent"]) and (not slot["pre_tp_canceled"]):
        has_tp_boot, ok_tp_boot = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if not ok_tp_boot:
            _log("WARN 查询TP_TAG委托失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
            return
        if has_tp_boot:
            slot["pre_tp_sent"] = True

    if slot["pre_tp_sent"] and (not slot["pre_tp_canceled"]):
        if hhmmss >= 145700:
            if DRY_RUN:
                ok_tp_c, has_tp_hold, _sl_h, has_tp_tr, _sl_tr = True, True, False, False, False
            else:
                ok_tp_c, has_tp_hold, _sl_h, has_tp_tr, _sl_tr = _check_closing_orders_flags(stock_code, include_sell=False)
            if (not DRY_RUN) and (not ok_tp_c):
                _log("WARN 14:57查询TP_TAG委托失败, 暂缓操作等待下秒重试: {0}".format(stock_code))
                return
            if has_tp_hold:
                _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, TP_TAG无法撤销, 停止重复撤单: {0}".format(stock_code))
                return
            if has_tp_tr:
                slot["pre_tp_canceled"] = True
                slot["sell_active"] = True
                slot["sell_reason"] = reason
                slot["sell_last_ts"] = _trading_now_sec()
                _log("14:57收盘集合竞价等待在途TP_TAG确认/解冻: {0}".format(stock_code))
                return
            slot["pre_tp_canceled"] = True
        else:
            c = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
            if DRY_RUN and c == 0:
                _log("[DRY_RUN演练撤单] {0} 模拟撤销预挂止盈单 TP_TAG".format(stock_code))
                c = 1
            slot["pre_tp_canceled"] = True
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            slot["sell_last_ts"] = _trading_now_sec()
            _log("已先撤高挂止盈单(撤{0}笔), 2秒解冻后立即按阶梯档位卖出 {1}: {2}".format(
                c, stock_code, reason))
            return

    tot, can_sell, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not DRY_RUN) and (not pos_ok):
        _log("WARN 查询持仓失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
        return
    if (not DRY_RUN) and tot > 0:
        _record_sell_pos_seen(slot, tot)
    if (not DRY_RUN) and tot <= 0:
        if _confirm_zero_pos(ContextInfo, slot, stock_code, "触发卖出前持仓归零"):
            _check_sell_slippage_once(slot, stock_code)
        return

    eff_shares = can_sell
    eff_reason = reason
    if DRY_RUN:
        eff_shares, is_sim = _dry_sell_shares(stock_code, tot, can_sell)
        if is_sim:
            eff_reason = "{0} (DRY_RUN零持仓模拟{1}股)".format(reason, eff_shares)

    if eff_shares <= 0:
        if DRY_RUN:
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
            return
        if not _is_account_online(ContextInfo):
            _log("WARN 账户离线/未就绪, 暂缓冻结股数核验等待下秒重试: {0}".format(stock_code))
            return
        if hhmmss >= 145700:
            ok_cl, has_tp_hold, has_sl_hold, has_tp_tr, has_sl_tr = _check_closing_orders_flags(stock_code, include_sell=True)
            if not ok_cl:
                _log("WARN 查询冻结委托状态失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
                return
            if has_tp_hold or has_sl_hold:
                _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, 维持现有卖单待撮合: {0}".format(stock_code))
                return
            if has_tp_tr or has_sl_tr:
                slot["sell_active"] = True
                slot["sell_reason"] = reason
                slot["sell_last_ts"] = _trading_now_sec()
                _log("14:57收盘集合竞价等待待撤卖单解冻: {0}".format(stock_code))
                return
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
            return
        has_tp, ok_tp = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_sl, ok_sl = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_tp) or (not ok_sl):
            _log("WARN 查询冻结委托状态失败, 暂缓卖出操作等待下秒重试: {0}".format(stock_code))
            return
        if has_tp or has_sl:
            _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
            _cancel_orders(ContextInfo, stock_code, SELL_TAG, record_oids=slot["handled_oids"])
            slot["sell_active"] = True
            slot["sell_reason"] = reason
            slot["sell_last_ts"] = _trading_now_sec()
            _log("可卖股数暂为0, 先撤活跃卖单待解冻: {0}".format(stock_code))
        else:
            slot["sell_active"] = True
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数为0(T+1冻结或无持仓), 停止卖出 {0}".format(stock_code))
        return

    if (not DRY_RUN) and 0 < eff_shares < 100 and eff_shares < tot:
        if not slot.get("odd_lot_warned"):
            slot["odd_lot_warned"] = True
            _log("[零股残余提醒] {0} 可卖仅{1}股(<100股且总仓{2}股), 交易所禁止零碎部卖, 停止发废单".format(stock_code, eff_shares, tot))
        return

    rung_lvl, rung_idx, hf_hit = _resolve_sell_rung_level(slot, hhmmss, _trading_now_sec(), next_step=False)
    sell_px = _round2(px_override) if px_override is not None else _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level=rung_lvl, zt_px=eff_zt)
    if sell_px <= 0.0:
        sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="cage_floor", zt_px=eff_zt)
    if _send_order(ContextInfo, False, stock_code, sell_px, eff_shares, eff_reason, tag=SELL_TAG):
        slot["sell_active"] = True
        slot["sell_reason"] = reason
        slot["sell_attempts"] += 1
        slot["sell_rung_idx"] = rung_idx
        if hf_hit:
            slot["sell_hard_floor_used"] = True
        slot["sell_last_ts"] = max(_trading_now_sec(), 9 * 3600 + 30 * 60)
        slot["sell_last_send_failed"] = False
    else:
        slot["sell_active"] = True
        slot["sell_reason"] = reason
        slot["sell_last_ts"] = _trading_now_sec()
        slot["sell_send_err_cnt"] += 1
        slot["sell_last_send_failed"] = True
        if slot["sell_send_err_cnt"] >= 5:
            slot["sell_done"] = True
            _log("ERR 卖单连续5次发单异常/拒单, 停止重试防刷屏: {0}".format(stock_code))
        elif slot["sell_send_err_cnt"] == 1:
            _log("WARN 首次发卖单异常未成, 已激活状态机2秒后自动重试: {0}".format(stock_code))


def _should_hold_sealed_zt(slot, tk, eff_zt):
    if eff_zt <= 0.0:
        return False
    if (
        (SELL_1455_MODE == "CLOSE_FORCE" and _hhmmss_int() >= 145500)
        or (SELL_1455_MODE == "FORCE_1454_SWAP" and _hhmmss_int() >= 145445)
        or (SELL_0925_CUT_BELOW >= 9000.0)
    ):
        return False
    rsn = str(slot.get("sell_reason") or "")
    if ("破位斩仓" in rsn) or ("清仓让路" in rsn) or ("全清让路" in rsn) or ("让位清仓" in rsn) or ("CLOSE_FORCE" in rsn) or ("FORCE_1454_SWAP" in rsn):
        return False
    if SELL_STRATEGY == "s_duli_kayidong":
        if ("越过止盈线" in rsn) or ("止盈" in rsn):
            return False
        if SELL_PRE_LIMIT_TP_PX > 0.0 and isinstance(tk, dict):
            cur_ref = _safe_pos_float(tk.get("lastPrice"), 0.0) or _safe_pos_float(tk.get("open"), 0.0)
            if cur_ref >= SELL_PRE_LIMIT_TP_PX:
                return False
    return _is_sealed_zt(tk, eff_zt)


def _maintain_active_sell_slot(ContextInfo, slot, stock_code, tk, dt_floor, hhmmss, pre_close=0.0, eff_zt=0.0):
    """维护已激活卖单(57次秒重发 / 预检拒单2s退避 / 14:57无笼子集合竞价 / 12s追卖)"""
    if slot["sell_done"] or (not slot["sell_active"]) or hhmmss < 93000 or hhmmss >= 145958:
        return

    tot, can_sell, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not DRY_RUN) and (not pos_ok):
        return
    if (not DRY_RUN) and tot > 0:
        _record_sell_pos_seen(slot, tot)
    if (not DRY_RUN) and tot <= 0:
        if _confirm_zero_pos(ContextInfo, slot, stock_code, "卖出完成持仓归零:"):
            _check_sell_slippage_once(slot, stock_code)
        return

    if SELL_1455_MODE == "CLOSE_FORCE" and 145500 <= hhmmss < 145700 and (stock_code == SELL_CODE) and _is_sealed_dt(tk, dt_floor):
        _cancel_pre_tp_on_close_force_dt(ContextInfo, slot, stock_code, hhmmss)

    now_tsec = _trading_now_sec()

    # P2.3: 57 废单或意外54外部撤单次秒重发
    if (not DRY_RUN) and slot["sell_attempts"] >= 1:
        _unused_act_cnt, rej_keys, can_keys = _inspect_orders(stock_code, SELL_TAG, slot["handled_oids"])
        retry_keys = list(rej_keys) + (list(can_keys) if (hhmmss < 145650 and (not slot.get("closing_auction_tried")) and (not slot.get("closing_unfreeze_done"))) else [])
        if retry_keys and can_sell > 0 and slot["sell_reject_cnt"] < 3:
            has_live_sl_57, ok_live_sl_57 = _has_order_with_statuses_safe(
                stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES
            )
            if ok_live_sl_57 and (not has_live_sl_57) and (_elapsed_sec_safe(slot, "sell_last_ts", now_tsec) >= 1):
                if _is_sealed_dt(tk, dt_floor) or _should_hold_sealed_zt(slot, tk, eff_zt):
                    return
                if 0 < tot < 100 and slot["sell_reject_cnt"] >= 1:
                    slot["sell_done"] = True
                    slot["sell_attempts"] = 99
                    _log("[零股残余停止重发] {0} 仅余{1}股(<100股)已遭柜台拒单, 请手工整笔清零, 停止反复报废单".format(stock_code, tot))
                    return
                for k in retry_keys:
                    slot["handled_oids"][k] = True
                slot["sell_reject_cnt"] += 1
                sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="cage_floor", zt_px=eff_zt)
                r_tag = "57废单" if rej_keys else "54外部撤单"
                _log("卖单遭{0}, 次秒立刻重发(#{1}): {2} px={3:.2f}".format(
                    r_tag, slot["sell_reject_cnt"], stock_code, sell_px))
                if _send_order(ContextInfo, False, stock_code, sell_px, can_sell,
                               "卖单{0}次秒重发#{1} ({2})".format(r_tag, slot["sell_reject_cnt"], slot["sell_reason"]),
                               tag=SELL_TAG):
                    slot["sell_last_ts"] = now_tsec
                    slot["sell_last_send_failed"] = False
                    slot["sell_error_pending"] = False
                    _lad_57 = _get_sell_ladder(slot.get("sell_init_level") or SELL_OPEN_INIT_LEVEL or "bid2")
                    slot["sell_rung_idx"] = len(_lad_57) - 1
                    slot["sell_hard_floor_used"] = True
                    if hhmmss >= 145700:
                        slot["closing_auction_tried"] = True
                else:
                    if slot["sell_attempts"] > 0:
                        slot["sell_attempts"] -= 1
                    slot["sell_last_ts"] = now_tsec
                    slot["sell_send_err_cnt"] += 1
                    slot["sell_last_send_failed"] = True
                    slot["closing_auction_tried"] = False
                return

    # R5-P1-2: 异步 orderError_callback 预检拒单受控恢复 (严格 >=2秒退避, 上限5次)
    if (not DRY_RUN) and slot.get("sell_error_pending"):
        if slot["sell_send_err_cnt"] >= 5:
            slot["sell_done"] = True
            slot["sell_error_pending"] = False
            _log("ERR 卖单连续5次预检拒单/失败, 停止重试防刷屏: {0}".format(stock_code))
            return
        if _elapsed_sec_safe(slot, "sell_error_ts", now_tsec) < 2:
            return
        has_sl_err, ok_sl_err = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if not ok_sl_err:
            return
        if (not has_sl_err) and can_sell > 0 and (_is_sealed_dt(tk, dt_floor) or _should_hold_sealed_zt(slot, tk, eff_zt)):
            return
        slot["sell_error_pending"] = False
        if (not has_sl_err) and can_sell > 0:
            if slot["sell_attempts"] > 0:
                slot["sell_attempts"] -= 1
            sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="cage_floor", zt_px=eff_zt)
            _log("卖单遭预检拒单(orderError), 2秒退避后受控重发(#{0}): {1} px={2:.2f}".format(
                slot["sell_send_err_cnt"], stock_code, sell_px))
            if _send_order(ContextInfo, False, stock_code, sell_px, can_sell,
                           "卖单预检拒单受控重发#{0} ({1})".format(slot["sell_send_err_cnt"], slot["sell_reason"]),
                           tag=SELL_TAG):
                slot["sell_attempts"] += 1
                slot["sell_last_ts"] = now_tsec
                slot["sell_last_send_failed"] = False
                _lad_er = _get_sell_ladder(slot.get("sell_init_level") or SELL_OPEN_INIT_LEVEL or "bid2")
                slot["sell_rung_idx"] = len(_lad_er) - 1
                slot["sell_hard_floor_used"] = True
                if hhmmss >= 145700:
                    slot["closing_auction_tried"] = True
            else:
                slot["sell_last_ts"] = now_tsec
                slot["sell_send_err_cnt"] += 1
                slot["sell_last_send_failed"] = True
                slot["closing_auction_tried"] = False
            return

    if slot["sell_send_err_cnt"] >= 5:
        if not slot["sell_done"]:
            slot["sell_done"] = True
            _log("ERR 卖单连续5次发单失败, 停止重试防刷屏: {0}".format(stock_code))
        return

    # 14:57:00 后收盘集合竞价严禁撤单, 有可卖股数直挂跌停价成交
    if (not DRY_RUN) and hhmmss >= 145700:
        if _elapsed_sec_safe(slot, "sell_last_ts", now_tsec) < 2:
            return
        if _is_sealed_dt(tk, dt_floor) or _should_hold_sealed_zt(slot, tk, eff_zt):
            return
        if not _is_account_online(ContextInfo):
            slot["thaw_miss_cnt"] = 0
            return
        ok_cl, has_tp_hold, has_sl_hold, has_tp_tr, has_sl_tr = _check_closing_orders_flags(stock_code, include_sell=True)
        if not ok_cl:
            return
        if can_sell == 0:
            if has_tp_hold or has_sl_hold:
                _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, 持仓已挂在途单不再撤单: {0}".format(stock_code))
                return
            if has_tp_tr or has_sl_tr:
                slot["thaw_miss_cnt"] = 0
                slot["sell_last_ts"] = now_tsec
                return
            slot["thaw_miss_cnt"] += 1
            slot["sell_last_ts"] = now_tsec
            thaw_lim = 10 if (slot.get("pre_tp_sent") or slot.get("sell_attempts", 0) >= 1 or slot.get("closing_unfreeze_done")) else 3
            if slot["thaw_miss_cnt"] >= thaw_lim:
                slot["sell_done"] = True
                slot["sell_attempts"] = 99
                _log("可卖股数持续为0且无活跃挂单(T+1冻结), 停止追卖: {0}".format(stock_code))
            return
        slot["thaw_miss_cnt"] = 0
        if has_sl_hold:
            _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, 保留既有卖单等待撮合: {0}".format(stock_code))
            return
        if has_tp_tr or has_sl_tr:
            slot["sell_last_ts"] = now_tsec
            return
        if slot.get("closing_auction_tried") and (not slot.get("sell_last_send_failed")):
            return
        sell_px = _calc_sell_order_px(tk, dt_floor, pre_close, hhmmss)
        msg = "14:57收盘集合竞价无笼子卖出 ({0})".format(slot["sell_reason"])
        if _send_order(ContextInfo, False, stock_code, sell_px, can_sell, msg, tag=SELL_TAG):
            slot["sell_attempts"] += 1
            slot["sell_last_ts"] = now_tsec
            slot["sell_last_send_failed"] = False
            slot["closing_auction_tried"] = True
        else:
            slot["sell_last_ts"] = now_tsec
            slot["sell_send_err_cnt"] += 1
            slot["sell_last_send_failed"] = True
        return

    late_unfreeze_first = (
        145630 <= hhmmss < 145652
        and slot["sell_attempts"] >= 1
        and _elapsed_sec_safe(slot, "sell_last_ts", now_tsec) >= 2
        and (not slot.get("closing_unfreeze_done"))
        and (not _should_hold_sealed_zt(slot, tk, eff_zt))
    )
    late_unfreeze_retry = (
        145642 <= hhmmss < 145654
        and bool(slot.get("closing_unfreeze_done"))
        and (not slot.get("closing_unfreeze_retry_done"))
        and _elapsed_sec_safe(slot, "sell_last_ts", now_tsec) >= 8
        and (not _should_hold_sealed_zt(slot, tk, eff_zt))
    )
    if (not DRY_RUN) and (late_unfreeze_first or late_unfreeze_retry) and (not _is_sealed_dt(tk, dt_floor)):
        has_sl_uf, ok_sl_uf = _has_order_with_statuses_safe(stock_code, SELL_TAG, _CANCELABLE_STATUSES)
        has_tp_uf, ok_tp_uf = _has_order_with_statuses_safe(stock_code, TP_TAG, _CANCELABLE_STATUSES)
        if ok_sl_uf and ok_tp_uf and (has_sl_uf or has_tp_uf or (late_unfreeze_first and can_sell == 0)):
            c_uf = 0
            if has_sl_uf or (late_unfreeze_first and can_sell == 0):
                c_uf += _cancel_orders(ContextInfo, stock_code, SELL_TAG, record_oids=slot["handled_oids"])
            if has_tp_uf or (late_unfreeze_first and can_sell == 0):
                c_uf += _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
            if late_unfreeze_retry:
                slot["closing_unfreeze_retry_done"] = True
            elif c_uf > 0 or ((not has_sl_uf) and (not has_tp_uf)):
                slot["closing_unfreeze_done"] = True
            slot["sell_last_ts"] = now_tsec
            if c_uf > 0 or has_sl_uf or has_tp_uf:
                _log("14:56尾盘解冻撤单({0}), 释放可卖筹码待14:57收盘竞价卖出: {1}".format(
                    "二次补撤" if late_unfreeze_retry else "首撤", stock_code))
            return

    init_lvl_cur = str(slot.get("sell_init_level") or SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
    ladder_cur = _get_sell_ladder(init_lvl_cur)
    max_attempts = max(4, len(ladder_cur))
    hard_floor_due = _is_sell_hard_floor_due(slot, now_tsec)
    if slot.get("closing_unfreeze_done"):
        return
    if slot["sell_attempts"] >= max_attempts and (not hard_floor_due):
        return

    step_sec = max(2, _safe_int(SELL_CHASE_STEP_SEC, 6))
    wait_sec = 2 if (slot["sell_attempts"] == 0 or slot.get("sell_last_send_failed") or hard_floor_due) else step_sec
    if _elapsed_sec_safe(slot, "sell_last_ts", now_tsec) < wait_sec:
        return
    if _is_sealed_dt(tk, dt_floor) or _should_hold_sealed_zt(slot, tk, eff_zt):
        return

    if DRY_RUN:
        if slot["sell_attempts"] >= 1 and hhmmss >= 145650:
            return
        if slot["pre_tp_sent"] and (not slot["pre_tp_canceled"]):
            if hhmmss >= 145700:
                _mark_sell_closing_hold(slot, "14:57收盘集合竞价禁撤期, TP_TAG无法撤销, 停止重复撤单: {0}".format(stock_code))
                return
            _log("[DRY_RUN演练撤单] {0} 模拟补撤预挂止盈单 TP_TAG".format(stock_code))
            slot["pre_tp_canceled"] = True
            slot["sell_last_ts"] = now_tsec
            return
        eff_shares, is_sim = _dry_sell_shares(stock_code, tot, can_sell)
        if eff_shares > 0:
            if slot["sell_attempts"] >= 1:
                _log("[DRY_RUN演练撤单] {0} 模拟撤销前序未成卖单准备追卖#{1}".format(
                    stock_code, slot["sell_attempts"] + 1))
            rung_lvl, rung_idx, hf_hit = _resolve_sell_rung_level(
                slot, hhmmss, now_tsec, next_step=(slot["sell_attempts"] >= 1 and (not slot.get("sell_last_send_failed")))
            )
            sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level=rung_lvl, zt_px=eff_zt)
            msg = slot["sell_reason"] if slot["sell_attempts"] == 0 else "卖单未成追卖#{0}[{1}] ({2})".format(
                slot["sell_attempts"] + 1, rung_lvl, slot["sell_reason"])
            if is_sim:
                msg = "{0} (DRY_RUN零持仓模拟{1}股)".format(msg, eff_shares)
            if _send_order(ContextInfo, False, stock_code, sell_px, eff_shares, msg, tag=SELL_TAG):
                slot["sell_attempts"] += 1
                slot["sell_rung_idx"] = rung_idx
                if hf_hit or rung_lvl == "cage_floor":
                    slot["sell_hard_floor_used"] = True
                slot["sell_last_ts"] = now_tsec
        else:
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("DRY_RUN 可卖股数为0(T+1冻结), 停止卖出: {0}".format(stock_code))
        return

    # 14:56:50-14:56:59 期间禁撤在途 SELL_TAG, 但若已无在途卖单且 can_sell>0 允许立即补发
    if slot["sell_attempts"] >= 1 and hhmmss >= 145650:
        has_sl_pre, ok_sl_pre = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_sl_pre) or has_sl_pre or can_sell == 0:
            return

    recheck_ts = now_tsec if wait_sec <= 2 else (now_tsec - (wait_sec - 2))

    if can_sell == 0:
        if not _is_account_online(ContextInfo):
            slot["thaw_miss_cnt"] = 0
            return
        c_tp = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
        if c_tp > 0:
            slot["sell_last_ts"] = recheck_ts
            slot["thaw_miss_cnt"] = 0
            _log("高挂止盈单股数未解冻, 继续补撤TP_TAG({0}笔): {1}".format(c_tp, stock_code))
            return
        c_st = _cancel_orders(ContextInfo, stock_code, SELL_TAG, record_oids=slot["handled_oids"])
        if c_st == 0:
            c_st = _cancel_orders(ContextInfo, stock_code, STRAT_TAG, exclude_tag=BUY_TAG, record_oids=slot["handled_oids"])
        if c_st > 0:
            slot["sell_last_ts"] = recheck_ts
            slot["thaw_miss_cnt"] = 0
            _log("卖单未成已撤旧重追({0}笔): {1}".format(c_st, stock_code))
            return
        has_tp_act, ok_tp_act = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_sl_act, ok_sl_act = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_tp_act) or (not ok_sl_act):
            return
        if has_tp_act or has_sl_act:
            slot["thaw_miss_cnt"] = 0
            slot["sell_last_ts"] = recheck_ts
            return
        slot["thaw_miss_cnt"] += 1
        slot["sell_last_ts"] = recheck_ts
        thaw_lim_c = 10 if (slot.get("pre_tp_sent") or slot.get("sell_attempts", 0) >= 1 or slot.get("closing_unfreeze_done")) else 3
        if slot["thaw_miss_cnt"] >= thaw_lim_c:
            slot["sell_done"] = True
            slot["sell_attempts"] = 99
            _log("可卖股数持续为0且无活跃挂单(T+1冻结), 停止追卖: {0}".format(stock_code))
        return

    slot["thaw_miss_cnt"] = 0
    has_tp_unk, ok_tp_unk = _has_order_with_statuses_safe(stock_code, TP_TAG, (255,))
    has_sl_unk, ok_sl_unk = _has_order_with_statuses_safe(stock_code, SELL_TAG, (255,))
    if (not ok_tp_unk) or (not ok_sl_unk):
        return
    if has_tp_unk or has_sl_unk:
        slot["sell_last_ts"] = recheck_ts
        return
    has_tp_live, ok_tp = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_ORDER_STATUSES)
    if not ok_tp:
        return
    if has_tp_live:
        c_tp = _cancel_orders(ContextInfo, stock_code, TP_TAG, record_oids=slot["handled_oids"])
        slot["sell_last_ts"] = recheck_ts
        if c_tp > 0:
            _log("尚有活跃TP_TAG止盈单, 补撤({0}笔)等待解冻: {1}".format(c_tp, stock_code))
        return
    has_sl_live, ok_sl = _has_order_with_statuses_safe(stock_code, SELL_TAG, _ACTIVE_ORDER_STATUSES)
    if not ok_sl:
        return
    if has_sl_live:
        c_st = _cancel_orders(ContextInfo, stock_code, SELL_TAG, record_oids=slot["handled_oids"])
        slot["sell_last_ts"] = recheck_ts
        if c_st > 0:
            _log("卖单{0}秒未成已撤旧重追: {1}".format(wait_sec, stock_code))
        return

    rung_lvl, rung_idx, hf_hit = _resolve_sell_rung_level(
        slot, hhmmss, now_tsec, next_step=(slot["sell_attempts"] >= 1 and (not slot.get("sell_last_send_failed")))
    )
    sell_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level=rung_lvl, zt_px=eff_zt)
    msg = slot["sell_reason"] if slot["sell_attempts"] == 0 else "卖单未成追卖#{0}[{1}] ({2})".format(
        slot["sell_attempts"] + 1, rung_lvl, slot["sell_reason"])
    if _send_order(ContextInfo, False, stock_code, sell_px, can_sell, msg, tag=SELL_TAG):
        slot["sell_attempts"] += 1
        slot["sell_rung_idx"] = rung_idx
        if hf_hit or rung_lvl == "cage_floor":
            slot["sell_hard_floor_used"] = True
        slot["sell_last_ts"] = now_tsec
        slot["sell_last_send_failed"] = False
    else:
        slot["sell_last_ts"] = now_tsec
        slot["sell_send_err_cnt"] += 1
        slot["sell_last_send_failed"] = True


def _check_pre_tp_health(ContextInfo, slot, stock_code, hhmmss):
    """P0.1+R5: 预挂止盈单 2 秒后核查 57/54 或 orderError_callback, 09:30 后自动解锁重挂/兑现"""
    if DRY_RUN or (not slot["pre_tp_sent"]) or slot["pre_tp_canceled"] or slot["sell_active"] or slot["sell_done"]:
        return
    if hhmmss < 93000 or hhmmss >= 145950:
        return
    now_tsec = _trading_now_sec()
    if _elapsed_sec_safe(slot, "pre_tp_sent_ts", now_tsec) < 2:
        return
    tot, can_tp, pos_ok = _get_pos_volumes_safe(stock_code)
    if not pos_ok:
        return
    if tot > 0:
        _record_sell_pos_seen(slot, tot)
    if tot <= 0:
        _confirm_zero_pos(ContextInfo, slot, stock_code, "预挂止盈守卫持仓归零:")
        return
    has_tp_live, ok_tp_live = _has_order_with_statuses_safe(stock_code, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    if (not ok_tp_live) or has_tp_live:
        return
    _unused_tp_act, rej_keys, can_keys = _inspect_orders(
        stock_code, TP_TAG, slot["handled_oids"], include_53_as_can=(can_tp > 0)
    )
    bad_keys = rej_keys + can_keys
    if not bad_keys:
        if slot.get("pre_tp_error_pending") and (_elapsed_sec_safe(slot, "pre_tp_error_ts", now_tsec) >= 2):
            slot["pre_tp_error_pending"] = False
            if slot["pre_tp_retry_cnt"] < 2 and int(slot.get("pre_tp_send_err_cnt", 0)) < 5:
                slot["pre_tp_retry_cnt"] += 1
                slot["pre_tp_sent"] = False
                _log("预挂止盈单遭预检拒单(orderError), 2秒退避后第{0}/2次自动补挂: {1}".format(
                    slot["pre_tp_retry_cnt"], stock_code))
            else:
                slot["pre_tp_canceled"] = True
                _log("预挂止盈单异常重试已达上限, 停止补挂: {0}".format(stock_code))
        return
    for k in bad_keys:
        slot["handled_oids"][k] = True
    slot["pre_tp_error_pending"] = False
    if slot["pre_tp_retry_cnt"] < 2:
        slot["pre_tp_retry_cnt"] += 1
        slot["pre_tp_sent"] = False
        kind = "废单57" if rej_keys else "意外撤单54/53"
        _log("预挂止盈单异常({0}), 解锁第{1}/2次自动补挂/兑现: {2}".format(
            kind, slot["pre_tp_retry_cnt"], stock_code))
    else:
        slot["pre_tp_canceled"] = True
        _log("预挂止盈单已达最大重试次数(2次), 停止补挂: {0}".format(stock_code))


def _completed_5m_bar_hhmm(hhmmss):
    """将当前 HHMMSS 映射为最近已收盘的 5 分钟 K 线结束时间 HHMM (0935..1130, 1305..1455)"""
    hh = int(hhmmss // 10000)
    mm = int((hhmmss % 10000) // 100)
    cur_hm = hh * 100 + mm
    if cur_hm < 935 or (1130 < cur_hm < 1305) or cur_hm >= 1500:
        return 0
    total_m = hh * 60 + mm
    bar_m = (total_m // 5) * 5
    if cur_hm <= 1130:
        if bar_m < 9 * 60 + 35:
            return 0
        return int((bar_m // 60) * 100 + (bar_m % 60))
    if bar_m < 13 * 60 + 5:
        return 0
    return int((bar_m // 60) * 100 + (bar_m % 60))


def _update_5m_bar_at_1130(ContextInfo, hhmmss):
    """补采 11:30:00至11:30:05 午盘收盘前最后一根5m状态(零发单), 防止午休跳过1130柱导致5d/5b漏判或误斩"""
    if not SELL_CODE:
        return
    slot = _get_sell_slot(SELL_CODE, is_basket=False)
    if slot["sell_done"] or slot["sell_active"] or int(slot.get("bar5m_last_hhmm", 0)) >= 1130:
        return
    ticks = _get_ticks_safe(ContextInfo, [SELL_CODE])
    tk = _get_fresh_tick_or_none(ticks, SELL_CODE)
    if not tk:
        return
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    if last_px <= 0.0:
        return
    pre_close = SELL_PRE_CLOSE if SELL_PRE_CLOSE > 0.0 else _safe_pos_float(tk.get("lastClose"), 0.0)
    eff_zt = SELL_ZT_PX if SELL_ZT_PX > 0.0 else _calc_zt_px(SELL_CODE, pre_close)
    is_zt = _is_sealed_zt(tk, eff_zt)
    vwap_now = _calc_vwap(tk, SELL_CODE, pre_close)
    slot["bar5m_last_hhmm"] = 1130
    if slot.get("bar5m_was_sealed") and (not is_zt):
        slot["bar5m_reopen_cnt"] = int(slot.get("bar5m_reopen_cnt", 0)) + 1
    slot["bar5m_was_sealed"] = bool(is_zt)
    if (not is_zt) and vwap_now > 0.0 and last_px < vwap_now - 1e-6:
        slot["bar5m_vwap_streak"] = int(slot.get("bar5m_vwap_streak", 0)) + 1
        if (SELL_STRATEGY == "s_2to3" and SELL_V232_2TO3_ENABLED and (not SELL_2TO3_BUY_DAY_SEALED)
                and SELL_2TO3_HOLD_DAY == 1 and SELL_2TO3_UNSEAL_HHMM > 0
                and 1130 >= SELL_2TO3_UNSEAL_HHMM and slot["bar5m_vwap_streak"] >= SELL_2TO3_UNSEAL_BARS):
            slot["bar5m_pending_1130_sell"] = True
    else:
        slot["bar5m_vwap_streak"] = 0


def _check_runtime_ex_div_rescale(slot, stock_code, tk):
    """Pit #5: 运行时检测隔夜除权除息(|live_pc/plan_pc-1|>0.5%)并自动按比例重算阈值(先验价位一致性防单帧毛刺)"""
    if slot.get("ex_div_warned") or SELL_PRE_CLOSE <= 0.0 or (not isinstance(tk, dict)):
        return (SELL_PRE_CLOSE, SELL_ZT_PX)
    live_pc = _safe_pos_float(tk.get("lastClose"), 0.0)
    if live_pc <= 0.0:
        return (SELL_PRE_CLOSE, SELL_ZT_PX)
    ref_px = _safe_pos_float(tk.get("lastPrice"), 0.0) or _safe_pos_float(tk.get("open"), 0.0)
    zt_chk = _resolve_eff_zt_cap(stock_code, 0.0, tk)
    if zt_chk <= 0.0:
        zt_chk = _calc_zt_px(stock_code, live_pc)
    dt_chk = _resolve_eff_dt_floor(stock_code, live_pc, tk)
    if ref_px <= 0.0 or (zt_chk > 0.0 and ref_px > zt_chk + 0.02) or (dt_chk > 0.0 and ref_px < dt_chk - 0.02):
        _log("WARN [EX_DIV_GLITCH_SKIP] {0} 首帧 lastClose={1:.2f} 与现价/开盘={2:.2f} 越界矛盾, 判为单帧毛刺跳过重算".format(
            stock_code, live_pc, ref_px))
        return (SELL_PRE_CLOSE, SELL_ZT_PX)
    slot["ex_div_warned"] = True
    if abs(live_pc / SELL_PRE_CLOSE - 1.0) <= 0.005:
        return (SELL_PRE_CLOSE, SELL_ZT_PX)
    ratio = live_pc / SELL_PRE_CLOSE
    old_pc = SELL_PRE_CLOSE
    g = globals()
    g["SELL_PRE_CLOSE"] = _round2(live_pc)
    g["SELL_ZT_PX"] = _calc_zt_px(stock_code, live_pc)
    for k in ("SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE", "SELL_PRE_LIMIT_TP_PX"):
        v = _safe_nonneg_float(g.get(k), 0.0)
        if 0.0 < v < 9000.0:
            g[k] = _round2(v * ratio)
    _log("WARN [EX_DIV_AUTO_RESCALE] 检测到 {0} 隔夜除权除息! 计划昨收={1:.2f} -> 实盘昨收={2:.2f} (比例={3:.4f}), 已重算涨停价与止盈斩仓线".format(
        stock_code, old_pc, live_pc, ratio))
    return (g["SELL_PRE_CLOSE"], g["SELL_ZT_PX"])


def _parse_5m_bar_rows(raw_md, stock_code, trade_date_str, max_hhmmss):
    td8 = str(trade_date_str or "").replace("-", "")
    rows = []
    data = raw_md.get(stock_code) if isinstance(raw_md, dict) else raw_md
    if data is None:
        return rows
    if hasattr(data, "iterrows") and hasattr(data, "index"):
        for idx_k, r in data.iterrows():
            rows.append((str(idx_k), _safe_pos_float(r.get("close"), 0.0), _safe_pos_float(r.get("high"), 0.0),
                         _safe_nonneg_float(r.get("volume"), 0.0), _safe_nonneg_float(r.get("amount"), 0.0)))
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                rows.append((str(item.get("time") or item.get("timetag") or ""),
                             _safe_pos_float(item.get("close"), 0.0), _safe_pos_float(item.get("high"), 0.0),
                             _safe_nonneg_float(item.get("volume"), 0.0), _safe_nonneg_float(item.get("amount"), 0.0)))
    out = []
    for ts_s, cl, hi, vol, amt in rows:
        digits = "".join(ch for ch in ts_s if ch.isdigit())
        if len(digits) < 12 or (td8 and (not digits.startswith(td8))):
            continue
        b_hms = _safe_int(digits[8:14].ljust(6, "0"), 0)
        b_hm = int(b_hms // 100)
        if b_hms > max_hhmmss or b_hm < 935 or b_hm > 1500 or cl <= 0.0:
            continue
        out.append((b_hm, cl, hi if hi > 0.0 else cl, vol, amt))
    out.sort(key=lambda x: x[0])
    return out


def _backfill_intraday_sell_state_on_restart(ContextInfo, slot, stock_code, pre_close, eff_zt, hhmmss):
    """Pit #2: 盘中重启(>=09:35)自动回填当日5m K线, 恢复 reopen_cnt / vwap_streak / zt_at_1030 / intraday_high"""
    if slot.get("restart_backfilled") or hhmmss < 93500:
        return
    if int(_G_STATE.get("start_hhmmss", 0)) < 93500 or int(slot.get("bar5m_last_hhmm", 0)) > 0:
        slot["restart_backfilled"] = True
        return
    slot["restart_backfilled"] = True
    fn = getattr(ContextInfo, "get_market_data_ex", None)
    if fn is None:
        _log("WARN [重启5m回填不可用] 盘中重启({0:06d})无 get_market_data_ex, {1} 5m状态从重启时刻起算".format(hhmmss, stock_code))
        return
    try:
        raw_md = fn(["close", "high", "volume", "amount"], [stock_code], period="5m", count=48, dividend_type="none")
        bars = _parse_5m_bar_rows(raw_md, stock_code, TRADE_DATE, hhmmss)
    except Exception as eb:
        _log("WARN [重启5m回填异常] {0}: {1}".format(stock_code, eb))
        return
    if not bars:
        _log("WARN [重启5m回填为空] 盘中重启({0:06d})未取到 {1} 当日5m数据, 5m状态从重启时刻起算".format(hhmmss, stock_code))
        return
    cum_v = 0.0
    cum_a = 0.0
    for b_hm, cl, hi, vol, amt in bars:
        slot["intraday_high"] = max(slot["intraday_high"], hi, cl)
        cum_v += vol
        cum_a += amt
        b_zt = (eff_zt > 0.0) and (cl >= eff_zt - 0.005)
        b_vwap = _calc_vwap({"amount": cum_a, "volume": cum_v, "lastPrice": cl, "lastClose": pre_close}, stock_code, pre_close)
        if slot.get("bar5m_was_sealed") and (not b_zt):
            slot["bar5m_reopen_cnt"] = int(slot.get("bar5m_reopen_cnt", 0)) + 1
        slot["bar5m_was_sealed"] = bool(b_zt)
        if (not b_zt) and b_vwap > 0.0 and cl < b_vwap - 1e-6:
            slot["bar5m_vwap_streak"] = int(slot.get("bar5m_vwap_streak", 0)) + 1
        else:
            slot["bar5m_vwap_streak"] = 0
        slot["bar5m_last_hhmm"] = b_hm
        if hhmmss > 103500 and (not slot["vwap_checked_1030"]) and b_hm == 1030:
            slot["vwap_checked_1030"] = True
            slot["zt_at_1030"] = bool(b_zt)
    _log("[重启5m回填] {0} 成功回填{1}根5m K线: reopen={2} streak={3} zt1030={4} high={5:.2f}".format(
        stock_code, len(bars), slot["bar5m_reopen_cnt"], slot["bar5m_vwap_streak"], slot["zt_at_1030"], slot["intraday_high"]))


def _emit_sell_guard_heartbeat(slot, stock_code, last_px, pre_close, vwap_now, is_zt, hhmmss):
    """V25.3 守卫心跳(纯百分比): 状态变化或满30分钟输出一次"""
    if hhmmss < 93000 or last_px <= 0.0 or pre_close <= 0.0 or slot.get("sell_done"):
        return
    if slot.get("sell_active"):
        cur_st = "SELLING"
    elif slot.get("guard_armed"):
        cur_st = "GUARD_ARMED"
    elif slot.get("trail20_armed"):
        cur_st = "TRAIL20_ARMED"
    elif is_zt:
        cur_st = "SEALED_ZT"
    else:
        cur_st = "HOLDING"
    now_s = _trading_now_sec()
    last_ts = int(slot.get("guard_hb_last_ts", 0))
    if cur_st == slot.get("guard_hb_last_state") and last_ts > 0 and _elapsed_sec_safe(slot, "guard_hb_last_ts", now_s) < 1800:
        return
    slot["guard_hb_last_ts"] = now_s
    slot["guard_hb_last_state"] = cur_st
    chg_pct = (last_px / pre_close - 1.0) * 100.0
    vwap_txt = "偏离均线{0:+.2f}%".format((last_px / vwap_now - 1.0) * 100.0) if vwap_now > 0.0 else "均线待算"
    _log("[守卫心跳] {0}({1}) 状态={2} | 当前涨 {3:+.2f}% | {4} | 护利={5} | 重开={6}".format(
        stock_code, SELL_STRATEGY, cur_st, chg_pct, vwap_txt,
        "已激活" if slot.get("guard_armed") else "未激活", int(slot.get("bar5m_reopen_cnt", 0))))


def _check_linked_bo_trigger(ContextInfo, slot, sell_code, tk, dt_floor, pre_close, eff_zt, hhmmss, pre_btk=None):
    """V25.3 场景C: BREAKOUT 盘中条件联动卖老仓 (warn_pct==0.0 仅触价瞬间触发; >0.0 触价或距触发<=WARN_PCT且高于开盘+0.3%)"""
    warn_pct = _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0)
    if warn_pct < 0.0 or BUY_MODE != "BREAKOUT" or (not BUY_CODE) or BUY_TRIGGER_PX <= 0.0:
        return False
    if hhmmss < 93000 or slot.get("sell_active") or slot.get("sell_done"):
        return False
    cancel_hhmm = _resolve_buy_cancel_hhmm()
    if hhmmss >= cancel_hhmm * 100:
        if not slot.get("linked_bo_expired_logged"):
            slot["linked_bo_expired_logged"] = True
            _log("[BREAKOUT联动到期] 新票 {0} 已过撤单线 {1} 未触警戒, 联动自动作废, 老仓 {2} 继续按原守卫持有".format(
                BUY_CODE, cancel_hhmm, sell_code))
        return False
    if isinstance(pre_btk, dict):
        btk = pre_btk
    else:
        bticks = _get_ticks_safe(ContextInfo, [BUY_CODE])
        btk = _get_fresh_tick_or_none(bticks, BUY_CODE)
    if not btk:
        return False
    b_last = _safe_pos_float(btk.get("lastPrice"), 0.0)
    b_open = _safe_pos_float(btk.get("open"), 0.0)
    if b_last <= 0.0:
        return False
    b_zt = _resolve_eff_zt_cap(BUY_CODE, BUY_LIMIT_PX, btk)
    if _is_sealed_zt(btk, b_zt):
        return False
    hit_trig = (b_last >= BUY_TRIGGER_PX - 1e-6)
    if warn_pct == 0.0:
        should_fire = hit_trig
    else:
        warn_px = _round2(BUY_TRIGGER_PX * (1.0 - warn_pct / 100.0))
        open_ok = (b_open <= 0.0) or (b_last > b_open * 1.003)
        should_fire = hit_trig or (b_last >= warn_px - 1e-6 and open_ok)
    if should_fire:
        dist_pct = (BUY_TRIGGER_PX / b_last - 1.0) * 100.0
        slot["linked_bo_armed"] = True
        lvl = SELL_OPEN_INIT_LEVEL if SELL_OPEN_INIT_LEVEL in ("bid1", "bid2", "bid3", "bid5", "cage_floor") else "bid2"
        _log("[BREAKOUT联动卖老仓] 新票 {0} 进入警戒区(距触发 {1:+.2f}% <= {2:.1f}%), 启动急卖清老仓 {3} ({4}+{5}s梯追)".format(
            BUY_CODE, dist_pct, warn_pct, sell_code, lvl, _safe_int(SELL_CHASE_STEP_SEC, 6)))
        _append_swap_ms_log({
            "event": "linked_bo_sell_arm",
            "code": str(sell_code or ""),
            "buy_code": str(BUY_CODE or ""),
            "dist_pct": float("{0:.3f}".format(dist_pct)),
            "warn_pct": warn_pct,
            "dry_run": DRY_RUN,
        })
        _trigger_sell_chase_slot(
            ContextInfo, slot, sell_code, tk, dt_floor,
            "BREAKOUT联动让位清仓(新票{0}距触价{1:+.2f}%)".format(BUY_CODE, dist_pct),
            None, pre_close, init_level=lvl, is_urgent=True, eff_zt=eff_zt,
        )
        return True
    return False


def _is_dirty_or_halted_tick(tk, pre_close, eff_zt, dt_floor, hhmmss):
    """V25.3 脏快照/临停/单帧毛刺过滤: 拦截越界价格毛刺与零盘口零成交停牌帧"""
    if hhmmss < 93000 or (not isinstance(tk, dict)):
        return (False, "")
    lp = _safe_pos_float(tk.get("lastPrice"), 0.0)
    if lp > 0.0 and pre_close > 0.0 and eff_zt > 0.0 and dt_floor > 0.0:
        if lp < dt_floor - 0.02 or lp > eff_zt + 0.02:
            return (True, "价格越界毛刺(last={0:.2f}不在[{1:.2f},{2:.2f}])".format(lp, dt_floor, eff_zt))
    if ("bidPrice" in tk) and ("askPrice" in tk) and ("volume" in tk):
        b1 = _first_pos(tk.get("bidPrice"), 0.0)
        a1 = _first_pos(tk.get("askPrice"), 0.0)
        vol = _safe_nonneg_float(tk.get("volume"), 0.0)
        if b1 <= 0.0 and a1 <= 0.0 and vol <= 0.0:
            return (True, "零盘口零成交(停牌/临停/脏快照)")
    return (False, "")


def _check_sell_single(ContextInfo, hhmmss):
    if not SELL_CODE:
        return
    slot = _get_sell_slot(SELL_CODE, is_basket=False)
    if slot["sell_done"]:
        return

    if not DRY_RUN:
        tot_pos, _, pos_ok = _get_pos_volumes_safe(SELL_CODE)
        if not pos_ok:
            return
        if tot_pos > 0:
            _sync_sell_slot_pos_and_base(slot, SELL_CODE, tot_pos)
        elif tot_pos <= 0:
            if slot["saw_pos"] or slot["pre_tp_sent"] or slot["sell_active"]:
                if _confirm_zero_pos(ContextInfo, slot, SELL_CODE, "单票卖出守卫持仓归零:"):
                    _check_sell_slippage_once(slot, SELL_CODE)
                return
            if not _is_account_online(ContextInfo):
                return

    ticks = _get_ticks_safe(ContextInfo, [SELL_CODE])
    tk = _get_fresh_tick_or_none(ticks, SELL_CODE)
    if not tk:
        return
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    high_px = _safe_pos_float(tk.get("high"), 0.0)
    open_px = _safe_pos_float(tk.get("open"), 0.0)
    if last_px <= 0.0 and open_px <= 0.0:
        return

    cfg_pc, cfg_zt = _check_runtime_ex_div_rescale(slot, SELL_CODE, tk)
    pre_close = cfg_pc if cfg_pc > 0.0 else _safe_pos_float(tk.get("lastClose"), 0.0)
    eff_zt = _resolve_eff_zt_cap(SELL_CODE, cfg_zt, tk) if (cfg_zt > 0.0 or pre_close > 0.0) else 0.0
    if eff_zt <= 0.0 and pre_close > 0.0:
        eff_zt = _calc_zt_px(SELL_CODE, pre_close)
    dt_floor = _resolve_eff_dt_floor(SELL_CODE, pre_close, tk)
    is_dirty, dirty_rsn = _is_dirty_or_halted_tick(tk, pre_close, eff_zt, dt_floor, hhmmss)
    if is_dirty:
        if not slot.get("dirty_tick_warned"):
            slot["dirty_tick_warned"] = True
            _log("WARN [DIRTY_TICK_FILTER] {0} 拦截异常行情帧防误卖: {1}".format(SELL_CODE, dirty_rsn))
        return
    eff_high = high_px if hhmmss >= 93000 else 0.0
    if eff_zt > 0.0 and eff_high > eff_zt + 0.02:
        eff_high = eff_zt
    slot["intraday_high"] = max(slot["intraday_high"], eff_high, last_px, open_px)
    _backfill_intraday_sell_state_on_restart(ContextInfo, slot, SELL_CODE, pre_close, eff_zt, hhmmss)

    if (not DRY_RUN) and (not slot["sell_active"]):
        if not _adopt_live_sell_slot(slot, SELL_CODE, "重启恢复在途卖单", log_adopted=True):
            return

    _check_pre_tp_health(ContextInfo, slot, SELL_CODE, hhmmss)

    if slot["sell_active"]:
        _maintain_active_sell_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor, hhmmss, pre_close, eff_zt)
        return

    is_zt = _is_sealed_zt(tk, eff_zt)
    ready_hms = _open_sell_ready_hhmmss()
    open_lvl = str(SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
    live_open_lvl = "bid2" if open_lvl == "prebury" else open_lvl

    # [卖点 1] 09:25 早盘低开破位斩仓 (9999为全天清仓兜底哨兵; V25.4支持3s起手+bid1上行拐头卖)
    ref_cut_px = open_px if open_px > 0.0 else (last_px if (SELL_0925_CUT_BELOW >= 9000.0 and hhmmss >= 92530) else 0.0)
    if SELL_0925_CUT_BELOW > 0.0 and ref_cut_px > 0.0 and ref_cut_px <= SELL_0925_CUT_BELOW and (hhmmss <= 93500 or SELL_0925_CUT_BELOW >= 9000.0):
        _record_open_sell_baseline_bid1(slot, tk, open_px, hhmmss, ready_hms)
        if hhmmss < ready_hms:
            if not slot.get("sell_open_wait_logged"):
                slot["sell_open_wait_logged"] = True
                _log("[V25.4开盘防砸盘] {0} 命中早盘斩仓/让位, 延后至 {1:06d} 按 {2} 观察/首发".format(SELL_CODE, ready_hms, open_lvl))
            return
        up_ok, up_note = _eval_open_sell_uptrend_gate(slot, SELL_CODE, tk, open_px, dt_floor, eff_zt, hhmmss, open_lvl)
        if not up_ok:
            return
        up_sfx = ("|" + up_note) if up_note else ""
        if open_lvl == "prebury" and hhmmss < 93000:
            pre_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=eff_zt)
            cut_reason = (
                "让位清仓(预埋防笼子) open={0:.2f} limit={1:.2f}".format(ref_cut_px, pre_px)
                if SELL_0925_CUT_BELOW >= 9000.0
                else "早盘破位斩仓(预埋) open={0:.2f}<={1:.2f}".format(ref_cut_px, SELL_0925_CUT_BELOW)
            )
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor, cut_reason, pre_px, pre_close, init_level="prebury", is_urgent=True, eff_zt=eff_zt)
        else:
            cut_reason = (
                "让位清仓({0}{1}) open={2:.2f}".format(live_open_lvl, up_sfx, ref_cut_px)
                if SELL_0925_CUT_BELOW >= 9000.0
                else "早盘破位斩仓({0}{1}) open={2:.2f}<={3:.2f}".format(live_open_lvl, up_sfx, ref_cut_px, SELL_0925_CUT_BELOW)
            )
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor, cut_reason, None, pre_close, init_level=live_open_lvl, is_urgent=True, eff_zt=eff_zt)
        return

    # [卖点 2] 09:25 早盘极高开非一字直接止盈 (V25.4按档位延迟/上行拐头首发)
    is_open_zt = (eff_zt > 0.0) and (open_px >= eff_zt - 0.005)
    if SELL_0925_TP_ABOVE > 0.0 and open_px >= SELL_0925_TP_ABOVE and (not is_open_zt) and hhmmss <= 93500:
        _record_open_sell_baseline_bid1(slot, tk, open_px, hhmmss, ready_hms)
        if hhmmss < ready_hms:
            if not slot.get("sell_open_wait_logged"):
                slot["sell_open_wait_logged"] = True
                _log("[V25.4开盘防砸盘] {0} 命中早盘极高开止盈, 延后至 {1:06d} 按 {2} 观察/首发".format(SELL_CODE, ready_hms, open_lvl))
            return
        up_ok2, up_note2 = _eval_open_sell_uptrend_gate(slot, SELL_CODE, tk, open_px, dt_floor, eff_zt, hhmmss, open_lvl)
        if not up_ok2:
            return
        up_sfx2 = ("|" + up_note2) if up_note2 else ""
        use_lvl = "prebury" if (open_lvl == "prebury" and hhmmss < 93000) else live_open_lvl
        pre_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=eff_zt) if use_lvl == "prebury" else None
        _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                 "早盘极高开直接止盈({0}{1}) open={2:.2f}>={3:.2f}".format(use_lvl, up_sfx2, open_px, SELL_0925_TP_ABOVE),
                                 pre_px, pre_close, init_level=use_lvl, is_urgent=True, eff_zt=eff_zt)
        return

    # [卖点 3] 盘前预挂固定限价止盈单 + 越过止盈线按阶梯兑现
    if SELL_PRE_LIMIT_TP_PX > 0.0 and hhmmss >= 92530 and hhmmss < 145950:
        ref_p = last_px if last_px > 0.0 else open_px
        if ((not slot["pre_tp_sent"]) or slot["pre_tp_canceled"]) and ((ref_p > 0.0 and ref_p >= SELL_PRE_LIMIT_TP_PX) or slot.get("uptrend_holding")):
            if ((not is_zt) or (SELL_STRATEGY == "s_duli_kayidong")) and (not _is_sealed_dt(tk, dt_floor)):
                _record_open_sell_baseline_bid1(slot, tk, open_px, hhmmss, ready_hms)
                if hhmmss < ready_hms:
                    if not slot.get("sell_open_wait_logged"):
                        slot["sell_open_wait_logged"] = True
                        _log("[V25.4开盘防砸盘] {0} 高开越过止盈线, 延后至 {1:06d} 按 {2} 观察/首发".format(SELL_CODE, ready_hms, open_lvl))
                    return
                if hhmmss < 93500:
                    up_ok3, up_note3 = _eval_open_sell_uptrend_gate(slot, SELL_CODE, tk, open_px, dt_floor, eff_zt, hhmmss, open_lvl)
                    if not up_ok3:
                        return
                else:
                    slot["uptrend_holding"] = False
                    up_note3 = ""
                up_sfx3 = ("|" + up_note3) if up_note3 else ""
                use_lvl = ("prebury" if (open_lvl == "prebury" and hhmmss < 93000) else live_open_lvl) if hhmmss < 93500 else "bid1"
                pre_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=eff_zt) if use_lvl == "prebury" else None
                tp_cmp = ">=" if (ref_p >= SELL_PRE_LIMIT_TP_PX) else "/"
                _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                         "越过止盈线立即兑现({0}{1}) ref={2:.2f}{3}TP={4:.2f}".format(use_lvl, up_sfx3, ref_p, tp_cmp, SELL_PRE_LIMIT_TP_PX),
                                         pre_px, pre_close, init_level=use_lvl, is_urgent=(hhmmss < 93500), eff_zt=eff_zt)
                return
            elif slot.get("uptrend_holding"):
                slot["uptrend_holding"] = False
                _log("[V25.4止盈续持释放] {0} {1:06d} 触发封涨停/封跌停跳过, 清除上行续持锁".format(SELL_CODE, hhmmss))
        elif (not slot["pre_tp_sent"]) and hhmmss < 145000:
            tp_px = _round2(SELL_PRE_LIMIT_TP_PX)
            zt_ok = (eff_zt <= 0.0) or (tp_px <= _round2(eff_zt))
            if not zt_ok:
                if not slot["pre_tp_zt_warned"]:
                    slot["pre_tp_zt_warned"] = True
                    _log("WARN 预挂止盈价 {0:.2f} 高于今日涨停价 {1:.2f}, 无法挂单".format(tp_px, eff_zt))
            else:
                has_tp_act, ok_tp_act = _has_order_with_statuses_safe(SELL_CODE, TP_TAG, _ACTIVE_OR_UNKNOWN_STATUSES) if (not DRY_RUN) else (False, True)
                if (not DRY_RUN) and (not ok_tp_act):
                    return
                if has_tp_act:
                    slot["pre_tp_sent"] = True
                    slot["pre_tp_sent_ts"] = _trading_now_sec()
                else:
                    tot_tp, can_sell, pos_ok = _get_pos_volumes_safe(SELL_CODE)
                    if (not DRY_RUN) and (not pos_ok):
                        return
                    eff_tp_shares = can_sell
                    tp_msg = "预挂守株待兔止盈单 target={0:.2f}".format(tp_px)
                    if DRY_RUN:
                        eff_tp_shares, is_sim = _dry_sell_shares(SELL_CODE, tot_tp, can_sell)
                        if is_sim:
                            tp_msg = "{0} (DRY_RUN零持仓模拟{1}股)".format(tp_msg, eff_tp_shares)
                    tp_err_cnt = int(slot.get("pre_tp_send_err_cnt", 0))
                    tp_backoff = (tp_err_cnt > 0) and (
                        (hhmmss < 93000) or (_elapsed_sec_safe(slot, "pre_tp_last_err_ts", _trading_now_sec()) < 2)
                    )
                    if eff_tp_shares <= 0:
                        if (not DRY_RUN) and tot_tp <= 0 and (not _is_account_online(ContextInfo)):
                            return
                        if not slot["pre_tp_t1_warned"]:
                            slot["pre_tp_t1_warned"] = True
                            _log("SKIP 预挂止盈 {0}: 可卖股数为0(T+1冻结)".format(SELL_CODE))
                    elif tp_err_cnt < 5 and (not tp_backoff):
                        if _send_order(ContextInfo, False, SELL_CODE, tp_px, eff_tp_shares, tp_msg, tag=TP_TAG):
                            slot["pre_tp_sent"] = True
                            slot["pre_tp_sent_ts"] = _trading_now_sec()
                        else:
                            slot["pre_tp_send_err_cnt"] = max(1, tp_err_cnt) if hhmmss < 93000 else (tp_err_cnt + 1)
                            slot["pre_tp_last_err_ts"] = _trading_now_sec()

    if hhmmss < 93000 or last_px <= 0.0:
        return

    # [卖点 3b] V25.3 场景C: BREAKOUT 盘中条件联动卖老仓
    if _check_linked_bo_trigger(ContextInfo, slot, SELL_CODE, tk, dt_floor, pre_close, eff_zt, hhmmss):
        return

    vwap_now = _calc_vwap(tk, SELL_CODE, pre_close)
    is_dt_locked = _is_sealed_dt(tk, dt_floor)
    bar_hhmm = _completed_5m_bar_hhmm(hhmmss)
    is_new_5m_bar = False
    if bar_hhmm > 0 and bar_hhmm > int(slot.get("bar5m_last_hhmm", 0)):
        slot["bar5m_last_hhmm"] = bar_hhmm
        is_new_5m_bar = True
        if slot.get("bar5m_was_sealed") and (not is_zt):
            slot["bar5m_reopen_cnt"] = int(slot.get("bar5m_reopen_cnt", 0)) + 1
        slot["bar5m_was_sealed"] = bool(is_zt)
        if (not is_zt) and vwap_now > 0.0 and last_px < vwap_now - 1e-6:
            slot["bar5m_vwap_streak"] = int(slot.get("bar5m_vwap_streak", 0)) + 1
        else:
            slot["bar5m_vwap_streak"] = 0

    # [卖点 4] 10:30:00-10:35:00 首帧单次快照判定 VWAP 并记录 zt_at_1030
    if 103000 <= hhmmss <= 103500 and (not slot["vwap_checked_1030"]):
        vwap = _calc_vwap(tk, SELL_CODE, pre_close) if (SELL_1030_VWAP_CUT and (not is_zt)) else 0.0
        if SELL_1030_VWAP_CUT and (not is_zt) and vwap <= 0.0 and hhmmss < 103455:
            return
        slot["vwap_checked_1030"] = True
        slot["zt_at_1030"] = bool(is_zt)
        if SELL_1030_VWAP_CUT and (not is_zt):
            if vwap > 0.0 and last_px < vwap - 1e-6:
                _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                         "一进二10:30单次快照破均线弱斩 last={0:.2f}<vwap={1:.2f}".format(last_px, vwap),
                                         None, pre_close, init_level="bid1", eff_zt=eff_zt)
                return
            _log("一进二10:30快照通过(last={0:.2f}, vwap={1:.2f}, zt_at_1030={2}), 持有至收盘".format(
                last_px, vwap, slot["zt_at_1030"]))

    # [卖点 5] 14:30 后炸板抢跑严格校验 zt_at_1030 == True
    if SELL_1430_ZHA_BAN_RUN and eff_zt > 0.0 and hhmmss >= 143000 and hhmmss < 145958 and (not is_zt):
        if slot["vwap_checked_1030"]:
            zhaban_ok = slot["zt_at_1030"]
        else:
            zhaban_ok = (not SELL_1430_REQUIRE_1030_ZT) and (high_px >= eff_zt - 0.005)
        if zhaban_ok:
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                     "一进二14:30炸板抢跑(10:30曾封板) high={0:.2f} last={1:.2f}".format(high_px, last_px),
                                     None, pre_close, init_level="bid1", eff_zt=eff_zt)
            return

    # [卖点 5b] V23.2 三进四专属: >=10:00 二次炸板且跌破分时均价线实时卖出
    if SELL_STRATEGY == "s_3to4" and SELL_V232_3TO4_ENABLED:
        if (not is_zt) and (not is_dt_locked) and SELL_3TO4_REOPEN_START_HHMM > 0:
            if hhmmss >= SELL_3TO4_REOPEN_START_HHMM * 100 and hhmmss < 145958:
                if int(slot.get("bar5m_reopen_cnt", 0)) >= SELL_3TO4_REOPEN_CNT_MIN and vwap_now > 0.0 and last_px < vwap_now - 1e-6:
                    _trigger_sell_chase_slot(
                        ContextInfo, slot, SELL_CODE, tk, dt_floor,
                        "V23.2三进四二次炸板破均价卖出 reopen={0} last={1:.2f}<vwap={2:.2f}".format(
                            slot["bar5m_reopen_cnt"], last_px, vwap_now),
                        None, pre_close, init_level="bid1", eff_zt=eff_zt,
                    )
                    return

    # [卖点 5c] V23.2 20cm专属: >=13:15 相对昨收峰值>=+8.0%回撤>=3.5pp且破分时均价锁盈 (D2限价止盈优先)
    is_v232_20cm_match = (
        (SELL_STRATEGY in ("s_20cm", "s_20cm_deepopen") and SELL_V232_20CM_ENABLED)
        or (SELL_STRATEGY == "s_duli_20cm" and SELL_V232_20CM_ENABLED and SELL_V232_DULI_20CM_ENABLED)
    )
    if is_v232_20cm_match:
        if pre_close > 0.0 and SELL_20CM_TRAIL_START_HHMM > 0 and hhmmss >= SELL_20CM_TRAIL_START_HHMM * 100 and hhmmss < 145958:
            if (not is_zt) and (not is_dt_locked):
                day_pk_pct = (slot["intraday_high"] / pre_close - 1.0) * 100.0
                cur_pct_20 = (last_px / pre_close - 1.0) * 100.0
                dd_pp = day_pk_pct - cur_pct_20
                if day_pk_pct >= SELL_20CM_TRAIL_ARM_PCT - 1e-6 and (not slot.get("trail20_armed")):
                    slot["trail20_armed"] = True
                    _log("V23.2_20cm午后锁盈开关激活! {0} 日内峰值=+{1:.2f}%>={2:.1f}%".format(
                        SELL_CODE, day_pk_pct, SELL_20CM_TRAIL_ARM_PCT))
                if day_pk_pct >= SELL_20CM_TRAIL_ARM_PCT - 1e-6 and dd_pp >= SELL_20CM_TRAIL_DD_PP - 1e-6:
                    if vwap_now > 0.0 and last_px < vwap_now - 1e-6:
                        _trigger_sell_chase_slot(
                            ContextInfo, slot, SELL_CODE, tk, dt_floor,
                            "V23.2_20cm午后回撤锁盈 peak=+{0:.2f}% cur={1:+.2f}% dd={2:.2f}pp last={3:.2f}<vwap={4:.2f}".format(
                                day_pk_pct, cur_pct_20, dd_pp, last_px, vwap_now),
                            None, pre_close, init_level="bid1", eff_zt=eff_zt,
                        )
                        return

    # [卖点 5d] V23.2 二进三专属: D3未涨停>=10:30连破4根5m均价 + 全体>=13:30连破3根5m均价且<=-2%
    if SELL_STRATEGY == "s_2to3" and SELL_V232_2TO3_ENABLED:
        if slot.get("bar5m_pending_1130_sell") and hhmmss >= 130000 and (not is_zt) and (not is_dt_locked):
            slot["bar5m_pending_1130_sell"] = False
            _trigger_sell_chase_slot(
                ContextInfo, slot, SELL_CODE, tk, dt_floor,
                "V23.2二进三11:30连破均价{0}根5m午盘开盘补卖 last={1:.2f}".format(
                    slot.get("bar5m_vwap_streak", 0), last_px),
                None, pre_close, init_level="bid1", eff_zt=eff_zt,
            )
            return
        if is_new_5m_bar and (not is_zt) and (not is_dt_locked):
            if (not SELL_2TO3_BUY_DAY_SEALED) and SELL_2TO3_HOLD_DAY == 1 and SELL_2TO3_UNSEAL_HHMM > 0:
                if bar_hhmm >= SELL_2TO3_UNSEAL_HHMM and int(slot.get("bar5m_vwap_streak", 0)) >= SELL_2TO3_UNSEAL_BARS:
                    _trigger_sell_chase_slot(
                        ContextInfo, slot, SELL_CODE, tk, dt_floor,
                        "V23.2二进三未涨停10:30连破均价{0}根5m卖出 last={1:.2f}<vwap={2:.2f}".format(
                            slot["bar5m_vwap_streak"], last_px, vwap_now),
                        None, pre_close, init_level="bid1", eff_zt=eff_zt,
                    )
                    return
            if pre_close > 0.0 and SELL_2TO3_PM_HHMM > 0 and bar_hhmm >= SELL_2TO3_PM_HHMM:
                cur_pct_23 = (last_px / pre_close - 1.0) * 100.0
                if int(slot.get("bar5m_vwap_streak", 0)) >= SELL_2TO3_PM_BARS and cur_pct_23 <= SELL_2TO3_PM_MAX_PCT + 1e-6:
                    _trigger_sell_chase_slot(
                        ContextInfo, slot, SELL_CODE, tk, dt_floor,
                        "V23.2二进三午后走弱连破均价{0}根且涨幅{1:.2f}%<={2:.1f}%卖出".format(
                            slot["bar5m_vwap_streak"], cur_pct_23, SELL_2TO3_PM_MAX_PCT),
                        None, pre_close, init_level="bid1", eff_zt=eff_zt,
                    )
                    return

    # [卖点 6] 仅二进三/三进四/四进五启用 13:45 护利线监控 (V23.2仅收紧三进四至+6.5%/+8.0%)
    if SELL_GUARD_START_HHMM > 0 and pre_close > 0.0:
        if SELL_STRATEGY in ("s_2to3", "s_3to4", "s_4to5"):
            eff_floor_pct = SELL_GUARD_FLOOR_PCT
            if SELL_STRATEGY == "s_3to4" and SELL_V232_3TO4_ENABLED:
                eff_floor_pct = max(eff_floor_pct, 8.0) if SELL_3TO4_RISK7_CNT >= 1 else max(eff_floor_pct, 6.5)
            act_px = _round2(pre_close * (1.0 + SELL_GUARD_ACTIVATE_PCT / 100.0))
            flr_px = _round2(pre_close * (1.0 + eff_floor_pct / 100.0))
            if slot["intraday_high"] >= act_px and (not slot["guard_armed"]):
                slot["guard_armed"] = True
                _log("护利开关已激活! {0} 日内最高={1:.2f}>={2:.2f}, 护利线={3:.2f}".format(
                    SELL_CODE, slot["intraday_high"], act_px, flr_px))
            if slot["guard_armed"] and hhmmss >= SELL_GUARD_START_HHMM * 100 and hhmmss < 145958:
                if (last_px <= flr_px) and (not is_zt):
                    _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                             "护利线止盈触发 last={0:.2f}<={1:.2f}".format(last_px, flr_px),
                                             None, pre_close, init_level="bid1", eff_zt=eff_zt)
                    return
        elif not slot["guard_ignored_logged"]:
            slot["guard_ignored_logged"] = True
            _log("策略 {0} 不适用13:45护利规则, 已自动屏蔽默认 SELL_GUARD_START_HHMM={1}".format(
                SELL_STRATEGY, SELL_GUARD_START_HHMM))

    # [卖点 6b] 独立四板 13:45 未封涨停自动清仓 (须 eff_zt>0 防误杀涨停; 封板续骑至首次断板; 13:45后开板即卖)
    if SELL_1455_MODE == "CLOSE_1345_NOT_ZT" and hhmmss >= 134500 and hhmmss < 145958 and eff_zt > 0.0 and (not is_zt):
        _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                 "13:45未封涨停自动清仓 last={0:.2f}".format(last_px), None, pre_close, init_level="bid1", eff_zt=eff_zt)
        return

    # [卖点 6c] 独立卡异动 T+2 强制尾盘清仓 (不豁免涨停; 封死跌停暂缓不刷废单, 开板立即卖出)
    if SELL_1455_MODE == "CLOSE_FORCE" and hhmmss >= 145500 and hhmmss < 145958:
        if is_dt_locked:
            _cancel_pre_tp_on_close_force_dt(ContextInfo, slot, SELL_CODE, hhmmss)
            if not slot.get("dt_defer_logged"):
                slot["dt_defer_logged"] = True
                _log("14:55 CLOSE_FORCE 遇封死跌停暂缓发单(DtDefer顺延至次日09:25清仓, 盘中开板立即卖出): {0}".format(SELL_CODE))
        else:
            _trigger_sell_chase_slot(
                ContextInfo, slot, SELL_CODE, tk, dt_floor,
                "14:55强制尾盘清仓(CLOSE_FORCE) last={0:.2f}".format(last_px),
                None, pre_close, init_level="bid1", eff_zt=eff_zt,
            )
            return

    # [卖点 6d] Phase 3: 14:54 尾盘独立四板联动清停泊仓 (FORCE_1454_SWAP, 急卖 bid2+6s/12s, 封跌停不卖防双仓)
    if SELL_1455_MODE == "FORCE_1454_SWAP" and 145445 <= hhmmss < 145958:
        if is_dt_locked:
            if not slot.get("dt_defer_logged"):
                slot["dt_defer_logged"] = True
                _log("14:54 FORCE_1454_SWAP 遇封死跌停放弃卖单(阻止尾盘换仓): {0}".format(SELL_CODE))
        else:
            lvl_1454 = SELL_OPEN_INIT_LEVEL if SELL_OPEN_INIT_LEVEL in ("bid1", "bid2", "bid3", "bid5", "cage_floor") else "bid2"
            _trigger_sell_chase_slot(
                ContextInfo, slot, SELL_CODE, tk, dt_floor,
                "14:54尾盘四板联动换仓(FORCE_1454_SWAP) last={0:.2f}".format(last_px),
                None, pre_close, init_level=lvl_1454, is_urgent=True, eff_zt=eff_zt,
            )
            return

    # [卖点 7] 14:55-14:56:35 持续盯盘真阳免死/超跌-1.5%, 14:56:40 后才最终锁仓留仓
    if SELL_1455_MODE not in ("NONE", "CLOSE_1345_NOT_ZT", "CLOSE_FORCE", "FORCE_1454_SWAP") and hhmmss >= 145500 and hhmmss < 145958 and eff_zt > 0.0 and (not is_zt):
        if SELL_1455_MODE == "CLOSE_NOT_ZT":
            _trigger_sell_chase_slot(ContextInfo, slot, SELL_CODE, tk, dt_floor,
                                     "14:55未封涨停尾盘清仓 last={0:.2f}".format(last_px), None, pre_close, init_level="bid1", eff_zt=eff_zt)
        elif SELL_1455_MODE == "KEEP_TRUE_YANG":
            if SELL_STRATEGY == "s_3to4" and SELL_V232_3TO4_ENABLED and SELL_3TO4_RISK7_CNT >= 1:
                _trigger_sell_chase_slot(
                    ContextInfo, slot, SELL_CODE, tk, dt_floor,
                    "V23.2三进四风险日(risk7={0}>=1)剥离首阴豁免尾盘清仓 last={1:.2f}".format(
                        SELL_3TO4_RISK7_CNT, last_px),
                    None, pre_close, init_level="bid1", eff_zt=eff_zt,
                )
            else:
                _eval_1455_tail_exempt_or_sell(
                    ContextInfo, slot, SELL_CODE, tk, dt_floor, pre_close, hhmmss,
                    _check_true_yang_exempt(SELL_STRATEGY, open_px, last_px, pre_close),
                    "尾盘断板破坏真阳免死清仓 open={0:.2f} last={1:.2f}".format(open_px, last_px),
                    "14:55暂满足真阳免死, 持续盯盘至14:56:35防尾盘跳水: {0}".format(SELL_CODE),
                    "14:56:40仍满足真阳免死, 最终锁定留仓! {0} open={1:.2f} last={2:.2f}".format(SELL_CODE, open_px, last_px),
                    eff_zt=eff_zt,
                )
        elif SELL_1455_MODE == "DROP_1_5":
            drop_line = _round2(pre_close * 0.985) if pre_close > 0.0 else 0.0
            _eval_1455_tail_exempt_or_sell(
                ContextInfo, slot, SELL_CODE, tk, dt_floor, pre_close, hhmmss,
                not (pre_close > 0.0 and last_px <= drop_line),
                "尾盘超跌较前收跌超1.5%去弱清仓 last={0:.2f}<={1:.2f}".format(last_px, drop_line),
                "14:55超跌暂未跌超1.5%, 持续盯盘至14:56:35防尾盘跳水: {0}".format(SELL_CODE),
                "14:56:40超跌跌幅仍未超1.5%, 最终锁定留仓博弈次日止盈! {0}".format(SELL_CODE),
                eff_zt=eff_zt,
            )

    _emit_sell_guard_heartbeat(slot, SELL_CODE, last_px, pre_close, vwap_now, is_zt, hhmmss)


def _eval_1455_tail_exempt_or_sell(ContextInfo, slot, stock_code, tk, dt_floor, pre_close, hhmmss,
                                   is_exempt, fail_reason, watch_msg, lock_msg, eff_zt=0.0):
    if not is_exempt:
        _trigger_sell_chase_slot(ContextInfo, slot, stock_code, tk, dt_floor, fail_reason, None, pre_close, init_level="bid1", is_urgent=False, eff_zt=eff_zt)
    elif hhmmss < 145640:
        if not slot["tail_watching_logged"]:
            slot["tail_watching_logged"] = True
            _log(watch_msg)
    else:
        slot["sell_active"] = True
        slot["sell_done"] = True
        slot["sell_attempts"] = 99
        _log(lock_msg)


def _check_sell_basket(ContextInfo, hhmmss):
    """P0.6: 反攻多股篮子卖出 (OPEN_CLEAR 冲突09:25全清让路 | CLOSE_CLEAR 第5天14:55尾盘全清)"""
    if not SELL_BASKET:
        return
    codes = _dedup_nonempty_codes(SELL_BASKET, exclude_code=SELL_CODE)
    if not codes:
        return
    if SELL_BASKET_MODE == "CLOSE_CLEAR" and (hhmmss < 145500 or hhmmss >= 145958):
        return

    ticks = _get_ticks_safe(ContextInfo, codes)
    bo_linked_basket = (
        SELL_BASKET_MODE == "OPEN_CLEAR"
        and BUY_MODE == "BREAKOUT"
        and bool(BUY_CODE)
        and _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0
        and hhmmss >= 93000
    )
    shared_bo_tk = None
    if bo_linked_basket:
        _btks_b = _get_ticks_safe(ContextInfo, [BUY_CODE])
        shared_bo_tk = _get_fresh_tick_or_none(_btks_b, BUY_CODE)
    for code in codes:
        slot = _get_sell_slot(code, is_basket=True)
        if slot["sell_done"]:
            continue
        if not DRY_RUN:
            tot_pos, _, pos_ok = _get_pos_volumes_safe(code)
            if not pos_ok:
                continue
            if tot_pos > 0:
                _sync_sell_slot_pos_and_base(slot, code, tot_pos)
            elif tot_pos <= 0:
                if _confirm_zero_pos(ContextInfo, slot, code, "篮子卖出持仓归零:"):
                    _check_sell_slippage_once(slot, code)
                continue

        tk = _get_fresh_tick_or_none(ticks, code)
        if not tk:
            continue
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        open_px = _safe_pos_float(tk.get("open"), 0.0)
        if last_px <= 0.0 and open_px <= 0.0:
            continue

        ref = SELL_BASKET_REF.get(code) if isinstance(SELL_BASKET_REF, dict) else {}
        if not isinstance(ref, dict):
            ref = {}
        pre_close = _safe_pos_float(ref.get("pre_close"), 0.0) or _safe_pos_float(tk.get("lastClose"), 0.0)
        ref_zt = _safe_pos_float(ref.get("zt"), 0.0)
        eff_zt = _resolve_eff_zt_cap(code, ref_zt, tk) if (ref_zt > 0.0 or pre_close > 0.0) else 0.0
        if eff_zt <= 0.0 and pre_close > 0.0:
            eff_zt = _calc_zt_px(code, pre_close)
        dt_floor = _resolve_eff_dt_floor(code, pre_close, tk)
        is_dirty_b, _dirty_rsn_b = _is_dirty_or_halted_tick(tk, pre_close, eff_zt, dt_floor, hhmmss)
        if is_dirty_b:
            continue

        if (not DRY_RUN) and (not slot["sell_active"]):
            if not _adopt_live_sell_slot(slot, code, "重启恢复篮子在途卖单"):
                continue

        if slot["sell_active"]:
            _maintain_active_sell_slot(ContextInfo, slot, code, tk, dt_floor, hhmmss, pre_close, eff_zt)
            continue

        if SELL_BASKET_MODE == "OPEN_CLEAR":
            if BUY_MODE == "BREAKOUT" and _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0:
                _check_linked_bo_trigger(ContextInfo, slot, code, tk, dt_floor, pre_close, eff_zt, hhmmss, pre_btk=shared_bo_tk)
                continue
            ready_hms_b = _open_sell_ready_hhmmss()
            open_lvl_b = str(SELL_OPEN_INIT_LEVEL or "bid2").strip().lower()
            open_px_b = _safe_pos_float(tk.get("open"), last_px)
            _record_open_sell_baseline_bid1(slot, tk, open_px_b, hhmmss, ready_hms_b)
            if hhmmss < ready_hms_b:
                if not slot.get("sell_open_wait_logged"):
                    slot["sell_open_wait_logged"] = True
                    _log("[V25.4开盘防砸盘] 篮子 {0} 延后至 {1:06d} 按 {2} 观察/首发".format(code, ready_hms_b, open_lvl_b))
                continue
            up_ok_b, up_note_b = _eval_open_sell_uptrend_gate(slot, code, tk, open_px_b, dt_floor, eff_zt, hhmmss, open_lvl_b)
            if not up_ok_b:
                continue
            up_sfx_b = ("|" + up_note_b) if up_note_b else ""
            use_lvl_b = "prebury" if (open_lvl_b == "prebury" and hhmmss < 93000) else ("bid2" if open_lvl_b == "prebury" else open_lvl_b)
            pre_px = _calc_sell_ladder_px(tk, dt_floor, pre_close, hhmmss, level="prebury", zt_px=eff_zt) if use_lvl_b == "prebury" else None
            _trigger_sell_chase_slot(ContextInfo, slot, code, tk, dt_floor,
                                     "反攻冲突一键全清让路({0}{1}) {2}".format(use_lvl_b, up_sfx_b, code), pre_px, pre_close,
                                     init_level=use_lvl_b, is_urgent=True, eff_zt=eff_zt)
        elif SELL_BASKET_MODE == "CLOSE_CLEAR" and 145500 <= hhmmss < 145958:
            if last_px <= 0.0:
                continue
            _trigger_sell_chase_slot(ContextInfo, slot, code, tk, dt_floor,
                                     "反攻第5日14:55尾盘全清 {0}".format(code), None, pre_close,
                                     init_level="bid1", is_urgent=False, eff_zt=eff_zt)

# --- [05_buy_engine.py] ---
def _record_buy_send_err(slot, stock_code):
    slot["send_err_cnt"] += 1
    slot["last_err_ts"] = _trading_now_sec()
    if slot["send_err_cnt"] >= 5:
        _finalize_buy_slot_stop(slot, "done", stock_code=stock_code)
        slot["retry_exhausted"] = True
        _log("ERR 买单连续5次发单异常/失败, 停止重试防刷屏: {0}".format(stock_code))


def _should_stop_chase_on_zero_shares(stock_code, cash_budget, lim_px, max_cash_cap, fixed_shares, theoretical_cap):
    if fixed_shares > 0:
        theo_sh, _ = _calc_buy_shares(stock_code, max(cash_budget, 1e12), lim_px, 1.0, max_cash_cap, fixed_shares)
        return theo_sh <= 0
    theo_avail = _safe_pos_float(theoretical_cap, 0.0)
    if theo_avail > 0.0:
        theo_sh, _ = _calc_buy_shares(stock_code, theo_avail, lim_px, 1.0, max_cash_cap, 0)
        return theo_sh <= 0
    return False


def _cap_rolling_fixed_shares(stock_code, max_aff_sh, rem_fixed):
    """边卖边买按固定股数滚动分批买入时, 科创板防止尾单落入<200股无法买入死区"""
    if rem_fixed <= 0 or max_aff_sh <= 0:
        return 0
    if _is_star_market(stock_code) and rem_fixed < 200:
        return 0
    if max_aff_sh >= rem_fixed:
        return rem_fixed
    if _is_star_market(stock_code) and (rem_fixed - max_aff_sh) < 200:
        adj = max_aff_sh - 200
        return adj if adj >= 200 else 0
    return max_aff_sh


def _wait_buy_retry_thaw(slot, cur_avail, threshold_cash, now_tsec):
    if cur_avail < threshold_cash:
        if int(slot.get("retry_thaw_ts", 0)) == 0:
            slot["retry_thaw_ts"] = now_tsec
            return True
        if _elapsed_sec_safe(slot, "retry_thaw_ts", now_tsec) < 15:
            return True
    slot["retry_thaw_need"] = 0.0
    slot["retry_thaw_ts"] = 0
    return False


def _resolve_basket_buy_ref(code):
    ref = BUY_BASKET_REF.get(code) if isinstance(BUY_BASKET_REF, dict) else {}
    if not isinstance(ref, dict):
        ref = {}
    open_ref = _safe_pos_float(ref.get("open"), 0.0)
    zt_px = _safe_pos_float(ref.get("zt"), 0.0)
    if zt_px <= 0.0:
        pc_ref = _safe_pos_float(ref.get("pre_close"), 0.0)
        if pc_ref > 0.0:
            zt_px = _calc_zt_px(code, pc_ref)
    return (open_ref, zt_px)


def _trigger_buy_chase_cancel(ContextInfo, slot, stock_code, now_tsec, log_msg):
    _cancel_orders(ContextInfo, stock_code, BUY_TAG)
    slot["chase_used"] = True
    slot["chase_pending"] = True
    slot["chase_ts"] = now_tsec
    slot["chase_cancel_retry"] = 0
    slot["chase_thaw_ts"] = 0
    _log(log_msg)


def _record_buy_order_sent(slot, lim_px, shares, base_c):
    slot["sent"] = True
    slot["sent_ts"] = _trading_now_sec()
    slot["sent_limit_px"] = lim_px
    if (not slot["pre_buried"]) or slot["pre_bury_px"] <= 0.0:
        slot["pre_bury_px"] = lim_px
    slot["committed_cash"] = base_c + _calc_order_commit_cash(shares, lim_px)
    slot["committed_cash_gross"] = base_c + float(shares) * _round2(lim_px)


def _finalize_dry_swap_batch(slot, fully_cleared, add_dry):
    slot["swap_batch_cnt"] = int(slot.get("swap_batch_cnt", 0)) + 1
    slot["dry_swap_spent"] = _safe_nonneg_float(slot.get("dry_swap_spent"), 0.0) + add_dry
    slot["committed_cash"] = 0.0
    slot["committed_cash_gross"] = 0.0
    slot["sent"] = False
    if fully_cleared:
        slot["done"] = True


def _apply_swap_prior_to_slot(slot, p_sh, p_amt, p_cnt):
    slot["swap_filled_shares"] = p_sh
    slot["swap_filled_amt"] = p_amt
    slot["swap_batch_filled_base"] = p_sh
    slot["swap_batch_amt_base"] = p_amt
    slot["swap_batch_cnt"] = max(1, p_cnt, int(slot.get("swap_batch_cnt", 0)))


def _apply_live_buy_rst_meta(slot, rst):
    for k in rst["term_keys"]:
        slot["handled_oids"][k] = True
    if slot["sent_limit_px"] <= 0.0 and rst["live_lim_px"] > 0.0:
        slot["sent_limit_px"] = rst["live_lim_px"]
        slot["pre_bury_px"] = rst["live_lim_px"]
    if slot["pre_bury_shares"] <= 0 and rst["live_orig_sh"] > 0:
        slot["pre_bury_shares"] = rst["live_orig_sh"]
    if slot["pre_bury_budget"] <= 0.0 and rst["live_orig_sh"] > 0 and rst["live_lim_px"] > 0.0:
        slot["pre_bury_budget"] = rst["live_partial_amt"] + rst["live_rem_commit"]
    if rst["has_chase_tag"]:
        slot["chase_used"] = True


def _restore_pre_bury_slot_on_adopt(slot, code, rst, tk=None, is_basket=False):
    """重启接管09:26预埋在途买单时恢复 pre_buried/open_ref_px/max_chase_pct/limit_px, 防止09:30:03双保险B静默失效"""
    if (not BUY_OPEN_PRE_BURY) or rst.get("live_is_chase") or rst.get("has_chase_tag") or slot.get("chase_mode"):
        return
    if (not is_basket) and BUY_MODE != "OPEN_DIRECT":
        return
    if is_basket and BUY_MODE != "BASKET":
        return
    if not rst.get("live_pre_0930"):
        return
    slot["pre_buried"] = True
    if slot["max_chase_pct"] <= 0.0:
        slot["max_chase_pct"] = _safe_nonneg_float(
            BUY_BASKET_MAX_CHASE_PCT if is_basket else BUY_OPEN_MAX_CHASE_PCT, 0.0
        )
    if slot["open_ref_px"] <= 0.0:
        if is_basket:
            open_ref_b, zt_b = _resolve_basket_buy_ref(code)
            if open_ref_b <= 0.0 and isinstance(tk, dict):
                open_ref_b = _safe_pos_float(tk.get("open"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            if open_ref_b > 0.0:
                slot["open_ref_px"] = open_ref_b
            if slot["limit_px"] <= 0.0 and zt_b > 0.0:
                slot["limit_px"] = zt_b
        else:
            open_ref_s = _safe_pos_float(BUY_OPEN_REF_PX, 0.0)
            if open_ref_s <= 0.0 and isinstance(tk, dict):
                open_ref_s = _safe_pos_float(tk.get("open"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            if open_ref_s > 0.0:
                slot["open_ref_px"] = open_ref_s
            if slot["limit_px"] <= 0.0 and _safe_pos_float(BUY_LIMIT_PX, 0.0) > 0.0:
                slot["limit_px"] = _safe_pos_float(BUY_LIMIT_PX, 0.0)
    if slot["limit_px"] <= 0.0 and isinstance(tk, dict):
        slot["limit_px"] = _resolve_eff_zt_cap(code, 0.0, tk)


def _can_chase_cancel_rem_lot(stock_code, slot):
    """部成55剩余未成股数不足最小买入单位(科创板200股/主板创业板100股)时, 禁止撤单重发避免尾单卡死"""
    rst_ch = _inspect_buy_restart_state(stock_code, BUY_TAG)
    if not rst_ch["ok"]:
        return False
    min_lot = 200 if _is_star_market(stock_code) else 100
    rem_sh = int(rst_ch.get("live_rem_sh", 0))
    if 0 < rem_sh < min_lot:
        slot["chase_used"] = True
        _log("SKIP 撤单补追 {0}: 在途未成余量{1}股不足最小买入单位({2}股), 保留原单防止尾单卡死".format(
            stock_code, rem_sh, min_lot))
        return False
    return True


def _apply_basket_live_chase_from_rst(slot, rst, prior_sh):
    if rst["live_is_chase"]:
        slot["chase_used"] = True
        slot["chase_mode"] = True
        slot["pre_chase_filled"] = prior_sh
        slot["filled_amt_acc"] = 0.0
        slot["chase_rem_budget"] = rst["live_partial_amt"] + rst["live_rem_commit"]


def _prepare_single_chase_budget(slot, avail, tot_new, is_swap_rolling):
    eff_avail = min(avail, slot["chase_rem_budget"]) if slot["chase_rem_budget"] > 0.0 else avail
    eff_max_c = max(0.0, BUY_MAX_CASH - _slot_batch_base_amt(slot)) if BUY_MAX_CASH > 0.0 else 0.0
    if BUY_MAX_CASH > 0.0 and eff_max_c < 100.0:
        if is_swap_rolling:
            _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
        else:
            slot["done"] = True
        return (True, eff_avail, eff_max_c)
    return (False, eff_avail, eff_max_c)


def _emit_bo_heartbeat_if_due(slot, stock_code, tk, cancel_hhmm, hhmmss):
    """V25.3 BREAKOUT 每60秒纯百分比盯盘心跳(严禁裸价格)"""
    if BUY_MODE != "BREAKOUT" or BUY_TRIGGER_PX <= 0.0 or (not isinstance(tk, dict)):
        return
    if hhmmss < 93000 or hhmmss >= cancel_hhmm * 100:
        return
    if slot.get("sent") or slot.get("done") or slot.get("canceled"):
        return
    now_s = _trading_now_sec()
    last_ts = int(slot.get("bo_hb_last_ts", 0))
    if last_ts > 0 and _elapsed_sec_safe(slot, "bo_hb_last_ts", now_s) < 60:
        return
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    pre_c = _safe_pos_float(tk.get("lastClose"), 0.0)
    if pre_c <= 0.0 and BUY_LIMIT_PX > 0.0:
        pre_c = _round2(BUY_LIMIT_PX / (1.0 + _limit_ratio(stock_code)))
    if last_px <= 0.0 or pre_c <= 0.0:
        return
    slot["bo_hb_last_ts"] = now_s
    cur_pct = (last_px / pre_c - 1.0) * 100.0
    trig_pct = (BUY_TRIGGER_PX / pre_c - 1.0) * 100.0
    gap_pp = trig_pct - cur_pct
    avail_w = _get_avail_cash() / 10000.0
    ch_hm = "{0:02d}:{1:02d}".format(int(cancel_hhmm // 100), int(cancel_hhmm % 100))
    _log("[BREAKOUT盯盘中] {0} 当前涨 {1:+.2f}% / 突破触发 {2:+.2f}% (差 {3:+.2f}pp) | {4}撤单 | 可用现金={5:.2f}万".format(
        stock_code, cur_pct, trig_pct, gap_pp, ch_hm, avail_w))


def _check_buy_slippage_once(slot, stock_code):
    if DRY_RUN or slot.get("slippage_checked") or (not slot.get("done")):
        return
    ref_px = 0.0
    lbl = "开盘参考价"
    if BUY_MODE == "BREAKOUT" and BUY_TRIGGER_PX > 0.0:
        ref_px = BUY_TRIGGER_PX
        lbl = "突破触发价"
    elif _safe_pos_float(slot.get("open_ref_px"), 0.0) > 0.0:
        ref_px = _safe_pos_float(slot.get("open_ref_px"), 0.0)
    elif BUY_OPEN_REF_PX > 0.0:
        ref_px = BUY_OPEN_REF_PX
    if ref_px <= 0.0:
        return
    ok_p, f_sh, f_amt, _tks = _inspect_buy_filled_progress(stock_code, BUY_TAG, slot["pre_bury_px"])
    if ok_p and f_sh > 0 and f_amt > 0.0:
        slot["slippage_checked"] = True
        _check_and_log_fill_slippage(True, stock_code, f_amt / float(f_sh), ref_px, lbl)


def _check_buy_slot_health(ContextInfo, slot, stock_code, hhmmss, cancel_hhmm, tk=None, is_basket=False):
    """买入委托核查57/54重发(保险A) + 09:30:03保险B + BREAKOUT 3秒穿价单次补追; 部成55绝不漏撤"""
    if slot["canceled"] or slot["done"]:
        return
    if hhmmss < 93000 or hhmmss >= cancel_hhmm * 100:
        return

    now_tsec = _trading_now_sec()

    # 保险B/突破补追等待撤单解冻阶段: 原单完全离开活跃态且资金解冻后再补追
    if slot["chase_pending"]:
        if DRY_RUN:
            slot["chase_pending"] = False
            return
        if not _is_account_online(ContextInfo):
            return
        has_live, ord_ok = _has_order_with_statuses_safe(stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        tot_new, _, pos_ok = _get_pos_volumes_safe(stock_code)
        if (not ord_ok) or (not pos_ok):
            return
        if has_live:
            if (_elapsed_sec_safe(slot, "chase_ts", now_tsec) >= 2) and hhmmss < 145700 and slot["chase_cancel_retry"] < 3:
                has_can_cp, ok_can_cp = _has_order_with_statuses_safe(stock_code, BUY_TAG, _CANCELABLE_STATUSES)
                if ok_can_cp and has_can_cp:
                    _cancel_orders(ContextInfo, stock_code, BUY_TAG)
                    slot["chase_cancel_retry"] += 1
                    slot["chase_ts"] = now_tsec
            return
        ok_p, filled_shares, filled_amt, term_keys = _inspect_buy_filled_progress(
            stock_code, BUY_TAG, slot["pre_bury_px"])
        if not ok_p:
            return
        if (len(term_keys) == 0) and (tot_new <= int(slot.get("swap_batch_filled_base", 0))):
            return
        base_sh = int(slot.get("swap_batch_filled_base", 0))
        base_amt = _safe_nonneg_float(slot.get("swap_batch_amt_base"), 0.0)
        batch_filled_sh = max(0, filled_shares - base_sh)
        batch_filled_amt = max(0.0, filled_amt - base_amt)
        batch_tot_new = max(0, tot_new - base_sh)
        if batch_filled_sh == 0 and batch_tot_new > 0:
            batch_filled_sh = batch_tot_new
            batch_filled_amt = float(batch_tot_new) * _safe_pos_float(slot["pre_bury_px"], 0.0)
        elif batch_tot_new > batch_filled_sh:
            batch_filled_amt += float(batch_tot_new - batch_filled_sh) * _safe_pos_float(slot["pre_bury_px"], 0.0)
            batch_filled_sh = batch_tot_new
        if slot["pre_bury_shares"] > 0 and batch_filled_sh >= slot["pre_bury_shares"]:
            slot["filled_amt_acc"] = batch_filled_amt
            slot["pre_chase_filled"] = base_sh + batch_filled_sh
            slot["chase_pending"] = False
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            if slot["done"]:
                _log("撤追期间原买单已全成({0}股), 无需补追: {1}".format(batch_filled_sh, stock_code))
            return
        rem_budget = max(0.0, slot["pre_bury_budget"] - batch_filled_amt) if slot["pre_bury_budget"] > 0.0 else 0.0
        rem_fixed = 0
        if (not is_basket) and BUY_FIXED_SHARES > 0:
            tot_rem_fixed = max(0, int(BUY_FIXED_SHARES) - int(base_sh + batch_filled_sh))
            if slot["pre_bury_shares"] > 0 and slot.get("swap_in_progress"):
                rem_fixed = max(0, min(tot_rem_fixed, int(slot["pre_bury_shares"]) - int(batch_filled_sh)))
            else:
                rem_fixed = tot_rem_fixed
            if rem_fixed <= 0:
                slot["filled_amt_acc"] = batch_filled_amt
                slot["pre_chase_filled"] = base_sh + batch_filled_sh
                slot["chase_pending"] = False
                _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
                return
        elif (is_basket or BUY_FIXED_SHARES == 0) and slot["pre_bury_budget"] > 0.0 and rem_budget <= 0.0:
            slot["filled_amt_acc"] = batch_filled_amt
            slot["pre_chase_filled"] = base_sh + batch_filled_sh
            slot["chase_pending"] = False
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            return

        min_lot = 200 if _is_star_market(stock_code) else 100
        ref_px = _safe_pos_float(slot.get("pre_bury_px"), 0.0) or _safe_pos_float(slot.get("open_ref_px"), 0.0)
        if isinstance(tk, dict):
            ask1_tk = _first_pos(tk.get("askPrice"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            if ask1_tk > 0.0:
                ref_px = ask1_tk
        need_min_cash = float(min_lot) * ref_px * 1.005 if ref_px > 0.0 else 0.0
        can_theo_lot = (rem_fixed >= min_lot) if ((not is_basket) and BUY_FIXED_SHARES > 0) else (
            (rem_budget <= 0.0) or (rem_budget >= need_min_cash)
        )
        if can_theo_lot and need_min_cash > 0.0:
            target_cash = need_min_cash
            if (not is_basket) and BUY_FIXED_SHARES > 0:
                target_cash = max(need_min_cash, float(rem_fixed) * ref_px * 1.005)
            elif rem_budget > 0.0:
                target_cash = max(need_min_cash, rem_budget * 0.98)
                if is_basket and _G_STATE.get("basket_ref_avail", 0.0) > 0.0:
                    other_c = 0.0
                    for oc, os_slot in _G_STATE.get("buy_basket", {}).items():
                        if oc != stock_code and _is_buy_slot_committed(os_slot):
                            other_c += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
                    exp_b = max(need_min_cash, (_G_STATE["basket_ref_avail"] - other_c) * 0.98)
                    target_cash = min(target_cash, exp_b)
            if _get_avail_cash() < target_cash:
                if slot.get("chase_thaw_ts", 0) == 0:
                    slot["chase_thaw_ts"] = now_tsec
                    return
                if _elapsed_sec_safe(slot, "chase_thaw_ts", now_tsec) < 18:
                    return

        for k in term_keys:
            slot["handled_oids"][k] = True
        slot["filled_amt_acc"] = batch_filled_amt
        slot["pre_chase_filled"] = base_sh + batch_filled_sh
        _reconcile_pre_filled_amt(slot, base_amt + batch_filled_amt)
        slot["committed_cash"] = base_amt + batch_filled_amt
        slot["committed_cash_gross"] = base_amt + batch_filled_amt
        slot["chase_pending"] = False
        slot["chase_rem_fixed"] = rem_fixed
        slot["chase_rem_budget"] = rem_budget
        slot["chase_mode"] = True
        slot["sent"] = False
        slot["order_error_pending"] = False
        slot["skip_warned"] = False
        _reset_buy_cash_freeze_state(slot)
        _log("撤单解冻完成(本批已成{0}股/{1:.2f}元), 立即按实时盘口补追剩余: {2}".format(
            batch_filled_sh, batch_filled_amt, stock_code))
        return

    if not slot["sent"]:
        return

    if DRY_RUN:
        if slot["pre_buried"] and (not slot["chase_used"]) and hhmmss >= 93003 and hhmmss < 145700 and isinstance(tk, dict):
            open_ref = slot["open_ref_px"]
            max_ok = _round2(open_ref * (1.0 + slot["max_chase_pct"] / 100.0)) if open_ref > 0.0 else 0.0
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            eff_ask = ask1 if ask1 > 0.0 else _safe_pos_float(tk.get("lastPrice"), 0.0)
            if slot["pre_bury_px"] > 0.0 and max_ok > slot["pre_bury_px"] and eff_ask > slot["pre_bury_px"] + 0.005 and eff_ask <= max_ok:
                slot["chase_used"] = True
                eff_cap = _resolve_eff_zt_cap(stock_code, slot["limit_px"], tk)
                cage_px = min(_calc_cage_buy_px(tk, eff_cap), max_ok)
                if eff_cap > 0.0:
                    cage_px = min(cage_px, _round2(eff_cap))
                _log("[DRY_RUN演练撤单] {0} 触发09:30双保险B: ask1={1:.2f}>预埋{2:.2f}(<=上限{3:.2f}), 模拟撤预埋并改按笼子{4:.2f}补追".format(
                    stock_code, eff_ask, slot["pre_bury_px"], max_ok, cage_px))
        elif (not is_basket) and BUY_MODE == "BREAKOUT" and BUY_BREAKOUT_CHASE_ONCE and (not slot["pre_buried"]) and (not slot["chase_used"]) and (_elapsed_sec_safe(slot, "sent_ts", now_tsec) >= 3) and hhmmss >= 93000 and hhmmss < 145700 and isinstance(tk, dict):
            last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            sent_lim = _safe_pos_float(slot.get("sent_limit_px"), 0.0)
            eff_cap = _resolve_eff_zt_cap(stock_code, _safe_pos_float(slot.get("limit_px"), 0.0) or _safe_pos_float(BUY_LIMIT_PX, 0.0), tk)
            lim_ok = (eff_cap <= 0.0) or (ask1 <= _round2(eff_cap) + 1e-6)
            if BUY_TRIGGER_PX > 0.0 and last_px >= BUY_TRIGGER_PX and sent_lim > 0.0 and ask1 > sent_lim + 0.005 and lim_ok and (not _is_sealed_zt(tk, eff_cap)):
                slot["chase_used"] = True
                cage_px = _calc_cage_buy_px(tk, eff_cap)
                _log("[DRY_RUN演练撤单] {0} 触发突破穿价单次补追: ask1={1:.2f}>原限价{2:.2f}, 模拟撤旧单并改按笼子{3:.2f}补追".format(
                    stock_code, ask1, sent_lim, cage_px))
        elif (not is_basket) and BUY_MODE == "TAIL_DIRECT" and (not slot["pre_buried"]) and (not slot["chase_used"]) and (_elapsed_sec_safe(slot, "sent_ts", now_tsec) >= 3) and hhmmss >= 145450 and hhmmss < 145655 and isinstance(tk, dict):
            ask1_t = _first_pos(tk.get("askPrice"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            sent_lim_t = _safe_pos_float(slot.get("sent_limit_px"), 0.0)
            pre_ct = _safe_pos_float(tk.get("lastClose"), 0.0) or (_round2(BUY_LIMIT_PX / 1.10) if BUY_LIMIT_PX > 0.0 else 0.0)
            max_ch_t = BUY_OPEN_MAX_CHASE_PCT if BUY_OPEN_MAX_CHASE_PCT >= 0.0 else 1.5
            max_ok_t = _round2(BUY_OPEN_REF_PX * (1.0 + max_ch_t / 100.0)) if BUY_OPEN_REF_PX > 0.0 else 0.0
            if pre_ct > 0.0 and max_ok_t > 0.0:
                max_ok_t = min(max_ok_t, _round2(pre_ct - 0.01))
            eff_cap_t = _resolve_eff_zt_cap(stock_code, _safe_pos_float(slot.get("limit_px"), 0.0) or _safe_pos_float(BUY_LIMIT_PX, 0.0), tk)
            if sent_lim_t > 0.0 and max_ok_t > sent_lim_t and ask1_t > sent_lim_t + 0.005 and ask1_t <= max_ok_t and (not _is_sealed_zt(tk, eff_cap_t)):
                slot["chase_used"] = True
                cage_px_t = min(max_ok_t, _calc_cage_buy_px(tk, eff_cap_t))
                _log("[DRY_RUN演练撤单] {0} 触发尾盘独立四板单次补追: ask1={1:.2f}>原限价{2:.2f}, 改按{3:.2f}补追".format(
                    stock_code, ask1_t, sent_lim_t, cage_px_t))
        return

    sent_elapsed_s = _elapsed_sec_safe(slot, "sent_ts", now_tsec)
    fast_filled_ok = False
    if slot.get("swap_in_progress") and (sent_elapsed_s < 2):
        has_live_f, ord_ok_f = _has_order_with_statuses_safe(stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if ord_ok_f and (not has_live_f):
            _act_f, rej_f, can_f = _inspect_orders(stock_code, BUY_TAG, slot["handled_oids"])
            if (not rej_f) and (not can_f):
                cmp_base = int(slot.get("pre_chase_filled", 0)) if slot.get("chase_mode") else int(slot.get("swap_batch_filled_base", 0))
                ok_pf, f_sh_f, _f_amt_f, _tks_f = _inspect_buy_filled_progress(stock_code, BUY_TAG, slot["pre_bury_px"])
                if ok_pf and f_sh_f > cmp_base:
                    fast_filled_ok = True

    if (not fast_filled_ok) and (sent_elapsed_s < 2):
        return
    if not _is_account_online(ContextInfo):
        return

    has_live, ord_ok = _has_order_with_statuses_safe(stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
    tot_new, _, pos_ok = _get_pos_volumes_safe(stock_code)
    if (not ord_ok) or (not pos_ok):
        return
    if has_live:
        if slot["pre_buried"] and (not slot["chase_used"]) and hhmmss >= 93003 and hhmmss < 145700 and isinstance(tk, dict):
            open_ref = slot["open_ref_px"]
            if open_ref <= 0.0:
                open_ref = _safe_pos_float(tk.get("open"), 0.0)
                if open_ref > 0.0:
                    slot["open_ref_px"] = open_ref
            max_ok = _round2(open_ref * (1.0 + slot["max_chase_pct"] / 100.0)) if open_ref > 0.0 else 0.0
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            eff_ask = ask1 if ask1 > 0.0 else _safe_pos_float(tk.get("lastPrice"), 0.0)
            if slot["pre_bury_px"] > 0.0 and max_ok > slot["pre_bury_px"] and eff_ask > slot["pre_bury_px"] + 0.005 and eff_ask <= max_ok:
                has_can, ok_can = _has_order_with_statuses_safe(stock_code, BUY_TAG, _CANCELABLE_STATUSES)
                if ok_can and has_can and _can_chase_cancel_rem_lot(stock_code, slot):
                    _trigger_buy_chase_cancel(
                        ContextInfo, slot, stock_code, now_tsec,
                        "触发09:30双保险B! {0} 开盘冲超预埋价({1:.2f}>{2:.2f}, 仍在容忍上限{3:.2f}内), 撤未成单后按实时盘口补追".format(
                            stock_code, eff_ask, slot["pre_bury_px"], max_ok),
                    )
        elif (not is_basket) and BUY_MODE == "BREAKOUT" and BUY_BREAKOUT_CHASE_ONCE and (not slot["pre_buried"]) and (not slot["chase_used"]) and (sent_elapsed_s >= 3) and hhmmss >= 93000 and hhmmss < 145700 and isinstance(tk, dict):
            last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
            ask1 = _first_pos(tk.get("askPrice"), 0.0)
            sent_lim = _safe_pos_float(slot.get("sent_limit_px"), 0.0)
            eff_cap = _resolve_eff_zt_cap(stock_code, _safe_pos_float(slot.get("limit_px"), 0.0) or _safe_pos_float(BUY_LIMIT_PX, 0.0), tk)
            lim_ok = (eff_cap <= 0.0) or (ask1 <= _round2(eff_cap) + 1e-6)
            if BUY_TRIGGER_PX > 0.0 and last_px >= BUY_TRIGGER_PX and sent_lim > 0.0 and ask1 > sent_lim + 0.005 and lim_ok and (not _is_sealed_zt(tk, eff_cap)):
                has_can_bk, ok_can_bk = _has_order_with_statuses_safe(stock_code, BUY_TAG, (50, 55))
                if ok_can_bk and has_can_bk and _can_chase_cancel_rem_lot(stock_code, slot):
                    _trigger_buy_chase_cancel(
                        ContextInfo, slot, stock_code, now_tsec,
                        "触发突破防穿价单次补追! {0} last={1:.2f}>={2:.2f}, ask1={3:.2f}>原限价{4:.2f}, 撤未成单后按+2%笼子补追".format(
                            stock_code, last_px, BUY_TRIGGER_PX, ask1, sent_lim),
                    )
        elif (not is_basket) and BUY_MODE == "TAIL_DIRECT" and (not slot["pre_buried"]) and (not slot["chase_used"]) and (sent_elapsed_s >= 3) and hhmmss >= 145450 and hhmmss < 145655 and isinstance(tk, dict):
            ask1_t = _first_pos(tk.get("askPrice"), 0.0) or _safe_pos_float(tk.get("lastPrice"), 0.0)
            sent_lim_t = _safe_pos_float(slot.get("sent_limit_px"), 0.0)
            pre_ct = _safe_pos_float(tk.get("lastClose"), 0.0) or (_round2(BUY_LIMIT_PX / 1.10) if BUY_LIMIT_PX > 0.0 else 0.0)
            max_ch_t = BUY_OPEN_MAX_CHASE_PCT if BUY_OPEN_MAX_CHASE_PCT >= 0.0 else 1.5
            max_ok_t = _round2(BUY_OPEN_REF_PX * (1.0 + max_ch_t / 100.0)) if BUY_OPEN_REF_PX > 0.0 else 0.0
            if pre_ct > 0.0 and max_ok_t > 0.0:
                max_ok_t = min(max_ok_t, _round2(pre_ct - 0.01))
            eff_cap_t = _resolve_eff_zt_cap(stock_code, _safe_pos_float(slot.get("limit_px"), 0.0) or _safe_pos_float(BUY_LIMIT_PX, 0.0), tk)
            if sent_lim_t > 0.0 and max_ok_t > sent_lim_t and ask1_t > sent_lim_t + 0.005 and ask1_t <= max_ok_t and (not _is_sealed_zt(tk, eff_cap_t)):
                has_can_t, ok_can_t = _has_order_with_statuses_safe(stock_code, BUY_TAG, (50, 55))
                if ok_can_t and has_can_t and _can_chase_cancel_rem_lot(stock_code, slot):
                    _trigger_buy_chase_cancel(
                        ContextInfo, slot, stock_code, now_tsec,
                        "触发尾盘独立四板单次补追! {0} ask1={1:.2f}>原限价{2:.2f}(<=上限{3:.2f}), 14:57前撤旧单补追".format(
                            stock_code, ask1_t, sent_lim_t, max_ok_t),
                    )
        return

    active_cnt, rej_keys, can_keys = _inspect_orders(stock_code, BUY_TAG, slot["handled_oids"])
    if active_cnt > 0:
        has_still_live, ok_sl2 = _has_order_with_statuses_safe(
            stock_code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES
        )
        if ok_sl2 and (not has_still_live):
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            _check_buy_slippage_once(slot, stock_code)
        return
    bad_keys = rej_keys + can_keys
    if not bad_keys:
        base_sh = int(slot.get("swap_batch_filled_base", 0))
        if (not slot["chase_mode"]) and tot_new > base_sh:
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            _check_buy_slippage_once(slot, stock_code)
        elif slot["chase_mode"] and tot_new > slot["pre_chase_filled"]:
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
            _check_buy_slippage_once(slot, stock_code)
        elif slot.get("order_error_pending"):
            if _elapsed_sec_safe(slot, "order_error_ts", now_tsec) < 2:
                return
            slot["order_error_pending"] = False
            prev_c = _safe_nonneg_float(slot.get("committed_cash"), 0.0)
            base_c = _slot_batch_base_amt(slot)
            unfreeze_c = max(0.0, prev_c - base_c)
            _reconcile_pre_filled_amt(slot, base_c)
            slot["committed_cash"] = base_c
            slot["committed_cash_gross"] = base_c
            was_unfrozen = bool(slot.get("cash_freeze_pending"))
            _reset_buy_cash_freeze_state(slot)
            if slot["send_err_cnt"] < 5 and (not slot["done"]):
                slot["sent"] = False
                slot["pre_buried"] = False
                if unfreeze_c > 0.0 and (not was_unfrozen):
                    slot["retry_thaw_need"] = unfreeze_c
                    slot["retry_thaw_ts"] = 0
                _log("买入委托遭柜台预检拒单(orderError), 2秒退避后解锁第{0}/5次受控重发: {1}".format(
                    slot["send_err_cnt"], stock_code))
        return
    for k in bad_keys:
        slot["handled_oids"][k] = True
    prev_c = _safe_nonneg_float(slot.get("committed_cash"), 0.0)
    base_c = _slot_batch_base_amt(slot)
    unfreeze_c = max(0.0, prev_c - base_c)
    base_sh = int(slot.get("swap_batch_filled_base", 0))
    if ((not slot["chase_mode"]) and tot_new > base_sh) or (slot["chase_mode"] and tot_new > int(slot.get("pre_chase_filled", 0))):
        if _is_slot_rolling_eligible(stock_code, slot):
            _complete_buy_batch_or_finish(slot, stock_code, tot_new, now_tsec, is_basket=is_basket)
        else:
            _finalize_buy_slot_stop(slot, "done", stock_code=stock_code)
        return
    _reconcile_pre_filled_amt(slot, base_c)
    slot["committed_cash"] = base_c
    slot["committed_cash_gross"] = base_c
    slot["order_error_pending"] = False
    was_unfrozen = bool(slot.get("cash_freeze_pending"))
    _reset_buy_cash_freeze_state(slot)
    if slot["retry_cnt"] < 2:
        slot["retry_cnt"] += 1
        slot["sent"] = False
        slot["pre_buried"] = False
        if unfreeze_c > 0.0 and (not was_unfrozen):
            slot["retry_thaw_need"] = unfreeze_c
            slot["retry_thaw_ts"] = 0
        kind = "废单57" if rej_keys else "意外撤单54"
        _log("买入委托异常({0}), 解锁第{1}/2次按实时盘口重发: {2}".format(
            kind, slot["retry_cnt"], stock_code))
    else:
        _finalize_buy_slot_stop(slot, "done", stock_code=stock_code)
        slot["retry_exhausted"] = True
        _log("买入委托异常且已达最大重试次数(2次), 停止重发防死循环: {0}".format(stock_code))


def _execute_open_direct_for_slot(ContextInfo, slot, stock_code, open_ref_px, limit_px, max_chase_pct,
                                  cash_budget, cash_ratio_arg, max_cash_cap, fixed_shares, hhmmss, tk, label,
                                  theoretical_cap=None, strict_no_pullback=False, rolling_rem_fixed=0):
    """共用的直买执行核心: 支持 09:26黄金+1.5%预埋(默认) / 09:30实时 / 保险B补追, 硬拦截 open_ref<=0 与一字涨停"""
    if slot["send_err_cnt"] >= 5:
        return False
    if slot["send_err_cnt"] > 0 and (_elapsed_sec_safe(slot, "last_err_ts", _trading_now_sec()) < 2):
        return False

    open_ref_px = _safe_pos_float(open_ref_px, 0.0)
    limit_px = _safe_pos_float(limit_px, 0.0)
    if open_ref_px <= 0.0:
        if not slot["ref_warned"]:
            slot["ref_warned"] = True
            _log("HARD BLOCK {0}: 漏填开盘参考价(open_ref<=0), 严禁退回按涨停价盲买!".format(stock_code))
        return False

    eff_lim_cap = _resolve_eff_zt_cap(stock_code, limit_px, tk)

    if eff_lim_cap > 0.0 and open_ref_px >= _round2(eff_lim_cap) - 0.005:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0} {1}: 开盘即一字涨停(open={2:.2f}>=zt={3:.2f}), 按规则跳过".format(
                label, stock_code, open_ref_px, eff_lim_cap))
        if BUY_MODE == "BASKET":
            slot["done"] = True
        return False

    if hhmmss < 93000:
        if _G_STATE.get("auto_json_buy_loaded") and (92950 < hhmmss < 93000):
            if not slot["pre_bury_logged"]:
                slot["pre_bury_logged"] = True
                _log("[AUTO_JSON] 09:29:51至09:29:59 预埋窗口已过, 等待 09:30:00 按实时ask1接入: {0}".format(stock_code))
            return False
        if not BUY_OPEN_PRE_BURY:
            if not slot["pre_bury_logged"]:
                slot["pre_bury_logged"] = True
                _log("等待09:30:00开盘按实时ask1下单 (BUY_OPEN_PRE_BURY=False): {0}".format(stock_code))
            return False
        lim_px = _calc_pre_bury_buy_px(open_ref_px, eff_lim_cap, max_chase_pct)
        shares, msg = _calc_buy_shares(stock_code, cash_budget, lim_px, cash_ratio_arg, max_cash_cap, fixed_shares)
        if shares <= 0:
            if not slot["skip_warned"]:
                slot["skip_warned"] = True
                _log("SKIP {0}: {1}".format(label, msg))
            return False
        eff_cr_arg = 1.0 if fixed_shares > 0 else min(1.0, _safe_pos_float(cash_ratio_arg, 1.0))
        eff_budget = _safe_pos_float(cash_budget, 0.0) * eff_cr_arg
        if _safe_pos_float(max_cash_cap, 0.0) > 0.0:
            eff_budget = min(eff_budget, _safe_pos_float(max_cash_cap, 0.0))
        _log("09:26黄金预埋{0} | 可用={1:.2f} 限价={2:.2f}(+1.5%/+0.06甜点) 股数={3}".format(
            label, cash_budget, lim_px, shares))
        if _send_order(ContextInfo, True, stock_code, lim_px, shares, "09:26黄金预埋{0}".format(label), tag=BUY_TAG):
            slot["sent"] = True
            slot["sent_ts"] = _trading_now_sec()
            slot["committed_cash"] = _calc_order_commit_cash(shares, lim_px)
            slot["committed_cash_gross"] = float(shares) * _round2(lim_px)
            slot["pre_buried"] = True
            slot["pre_bury_px"] = lim_px
            slot["pre_bury_shares"] = shares
            slot["pre_bury_budget"] = eff_budget
            slot["open_ref_px"] = open_ref_px
            slot["max_chase_pct"] = max_chase_pct
            slot["limit_px"] = eff_lim_cap
            return True
        _record_buy_send_err(slot, stock_code)
        return False

    if not isinstance(tk, dict):
        return False
    last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
    if last_px <= 0.0:
        return False
    eff_lim_cap = _resolve_eff_zt_cap(stock_code, limit_px, tk)
    if eff_lim_cap > 0.0 and open_ref_px >= _round2(eff_lim_cap) - 0.005:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0} {1}: 开盘即一字涨停(open={2:.2f}>=zt={3:.2f}), 按规则跳过".format(
                label, stock_code, open_ref_px, eff_lim_cap))
        if BUY_MODE == "BASKET":
            slot["done"] = True
        return False
    max_ok_px = _round2(open_ref_px * (1.0 + max_chase_pct / 100.0))
    ask1 = _first_pos(tk.get("askPrice"), 0.0) or last_px
    if strict_no_pullback and _is_sealed_zt(tk, eff_lim_cap):
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("边卖边买目标股已封死涨停, 停止追加买入: {0}".format(stock_code))
        return False

    over_chase_cap = (ask1 > max_ok_px)
    if over_chase_cap:
        if strict_no_pullback:
            if not slot["skip_warned"]:
                slot["skip_warned"] = True
                _log("边卖边买价格超追价上限(+{0:.1f}%: {1:.2f}>{2:.2f}), 停止追加买入: {3}".format(
                    max_chase_pct, ask1, max_ok_px, stock_code))
            return False
        lim_px = min(max_ok_px, _round2(eff_lim_cap)) if eff_lim_cap > 0.0 else max_ok_px
    else:
        cage_px = _calc_cage_buy_px(tk, eff_lim_cap)
        lim_px = min(cage_px, max_ok_px)
        if eff_lim_cap > 0.0:
            lim_px = min(lim_px, _round2(eff_lim_cap))

    shares, msg = _calc_buy_shares(stock_code, cash_budget, lim_px, cash_ratio_arg, max_cash_cap, fixed_shares)
    if rolling_rem_fixed > 0 and fixed_shares == 0 and shares > 0:
        shares = _cap_rolling_fixed_shares(stock_code, shares, rolling_rem_fixed)
    if shares <= 0:
        if not slot["skip_warned"]:
            slot["skip_warned"] = True
            _log("SKIP {0}: {1}".format(label, msg))
        if (not slot.get("swap_in_progress")) and slot["chase_mode"] and _should_stop_chase_on_zero_shares(
            stock_code, cash_budget, lim_px, max_cash_cap, fixed_shares, theoretical_cap
        ):
            slot["done"] = True
        return False

    if over_chase_cap:
        _log("急拉超+{0:.1f}%({1:.2f}>{2:.2f}), {3}挂上限等回踩 限价={4:.2f} 股数={5}".format(
            max_chase_pct, ask1, max_ok_px, label, lim_px, shares))
        reason_str = "09:30{0}超容忍挂等回踩(上限+{1:.1f}%)".format(label, max_chase_pct)
    else:
        _log("09:30{0} | ask1={1:.2f}<=上限{2:.2f} | 买入限价={3:.2f} 股数={4}".format(
            label, ask1, max_ok_px, lim_px, shares))
        reason_str = "09:30{0}笼子顶格扫入(ask1={1:.2f})".format(label, ask1)

    base_c = _slot_batch_base_amt(slot)
    ord_tag = BUY_CHASE_TAG if slot.get("chase_mode") else BUY_TAG
    if _send_order(ContextInfo, True, stock_code, lim_px, shares, reason_str, tag=ord_tag):
        _record_buy_order_sent(slot, lim_px, shares, base_c)
        return True
    _record_buy_send_err(slot, stock_code)
    return False


def _try_cancel_timeout_buy(ContextInfo, slot, code, cancel_hhmm, hhmmss, label):
    """R6-P0-2: 超时买单撤单门禁(确认在线且无活单或撤单成功才置canceled=True)"""
    if DRY_RUN:
        if hhmmss >= 145700:
            _log("14:57收盘集合竞价禁撤期, 跳过买单超时撤单: {0}".format(code))
        elif slot["sent"] or slot["chase_pending"]:
            _log("[DRY_RUN演练超时撤单] {0} 已到{1}截止时间 {2}, 模拟撤单".format(code, label, cancel_hhmm))
        else:
            _log("{0}已过截止时间 {1}, 自动放弃未触发买单 {2}".format(label, cancel_hhmm, code))
        _finalize_buy_slot_stop(slot, "canceled")
        return True
    if hhmmss >= 145700:
        _log("14:57收盘集合竞价禁撤期, 跳过买单超时撤单: {0}".format(code))
        _finalize_buy_slot_stop(slot, "canceled", stock_code=code)
        return True
    if not _is_account_online(ContextInfo):
        return False
    has_live_b, ord_ok = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_ORDER_STATUSES)
    has_unk_b, ord_ok_u = _has_order_with_statuses_safe(code, BUY_TAG, (255,))
    if (not ord_ok) or (not ord_ok_u):
        return False
    if has_live_b:
        now_tsec = _trading_now_sec()
        last_tc = int(slot.get("timeout_cancel_ts", 0))
        if last_tc == 0 or _elapsed_sec_safe(slot, "timeout_cancel_ts", now_tsec) >= 2:
            c = _cancel_orders(ContextInfo, code, BUY_TAG)
            if c <= 0:
                return False
            slot["timeout_cancel_ts"] = now_tsec
            _log("已过截止时间 {0} 触发{1}买单超时撤单({2}笔): {3}".format(cancel_hhmm, label, c, code))
        still_live_b, ok_sl_b = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        if (not ok_sl_b) or still_live_b:
            if has_unk_b:
                _log("WARN {0}过截止时间 {1} 遇未知状态255委托, 暂缓放弃等待柜台明确状态: {2}".format(label, cancel_hhmm, code))
            return False
    elif has_unk_b:
        _log("WARN {0}过截止时间 {1} 遇未知状态255委托, 暂缓放弃等待柜台明确状态: {2}".format(label, cancel_hhmm, code))
        return False
    elif int(slot.get("timeout_cancel_ts", 0)) > 0:
        _log("{0}超时撤单已确认离开在途态({1}): {2}".format(label, cancel_hhmm, code))
    else:
        _log("{0}已过截止时间 {1}, 自动放弃未触发买单 {2}".format(label, cancel_hhmm, code))
    _finalize_buy_slot_stop(slot, "canceled", stock_code=code)
    return True


def _check_buy_single(ContextInfo, hhmmss, cancel_hhmm):
    slot = _get_buy_slot(BUY_CODE, is_basket=False)
    tk_buy = None
    need_tick_now = (
        (BUY_MODE == "OPEN_DIRECT" and hhmmss >= 92530)
        or (BUY_MODE == "BREAKOUT" and hhmmss >= 93000)
        or (BUY_MODE == "TAIL_DIRECT" and hhmmss >= 145400 and hhmmss < 145950)
    )
    if need_tick_now and (slot["sent"] or (not slot["done"] and not slot["canceled"] and not slot["chase_pending"])):
        ticks = _get_ticks_safe(ContextInfo, [BUY_CODE])
        tk_buy = _get_fresh_tick_or_none(ticks, BUY_CODE)
    _check_buy_slot_health(ContextInfo, slot, BUY_CODE, hhmmss, cancel_hhmm, tk=tk_buy, is_basket=False)
    if slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"]:
        return
    if hhmmss >= cancel_hhmm * 100:
        _try_cancel_timeout_buy(ContextInfo, slot, BUY_CODE, cancel_hhmm, hhmmss, "买入")
        return
    max_open_hms = 93500 if _has_swap_config() else 93030
    if (_G_STATE.get("auto_json_buy_loaded") and BUY_MODE == "OPEN_DIRECT" and hhmmss > max_open_hms
            and (not slot["sent"]) and (not slot["pre_buried"]) and (not slot["chase_mode"])
            and (not slot.get("swap_in_progress")) and slot["retry_cnt"] == 0):
        if not _G_STATE.get("auto_json_stale_open_logged"):
            _G_STATE["auto_json_stale_open_logged"] = True
            if _has_swap_config():
                _log("换仓OPEN_DIRECT已过09:35:00时窗, 放弃过期早盘追买: {0}".format(BUY_CODE))
            else:
                _log("[AUTO_JSON] 铁锁4时窗保护: OPEN_DIRECT 已超 09:30:30 且未发出首单, 停止补发过时预埋: {0}".format(BUY_CODE))
        _finalize_buy_slot_stop(slot, "canceled", stock_code=BUY_CODE)
        return

    if BUY_MODE == "BREAKOUT":
        _emit_bo_heartbeat_if_due(slot, BUY_CODE, tk_buy, cancel_hhmm, hhmmss)

    is_1454_swap = (
        BUY_MODE == "TAIL_DIRECT"
        and SELL_1455_MODE == "FORCE_1454_SWAP"
        and BUY_SWAP_INCREMENTAL
        and bool(SELL_CODE)
    )
    if BUY_MODE == "TAIL_DIRECT":
        if hhmmss < 145450:
            return
        if hhmmss >= 145940:
            _finalize_buy_slot_stop(slot, "canceled", stock_code=BUY_CODE)
            return
        if is_1454_swap:
            gate_open, fully_cleared, rolling_active = _evaluate_swap_gate(ContextInfo, hhmmss, BUY_CODE)
            if not gate_open:
                return
        else:
            gate_open, fully_cleared, rolling_active = True, True, False
    else:
        gate_open, fully_cleared, rolling_active = _evaluate_swap_gate(ContextInfo, hhmmss, BUY_CODE)
        if not gate_open:
            return
        if BUY_MODE == "BREAKOUT" and hhmmss < 93000:
            return

    avail, avail_ok = _get_avail_cash_safe()
    if avail_ok:
        _G_STATE["last_avail_cash"] = avail

    if (not DRY_RUN) and _safe_pos_float(slot.get("retry_thaw_need"), 0.0) > 0.0:
        exp_thaw = slot["retry_thaw_need"]
        if slot["chase_mode"] and slot["chase_rem_budget"] > 0.0:
            exp_thaw = min(exp_thaw, slot["chase_rem_budget"])
        if BUY_MAX_CASH > 0.0:
            exp_thaw = min(exp_thaw, BUY_MAX_CASH)
        eff_cr = BUY_CASH_RATIO if ((not slot["chase_mode"]) and (not slot.get("swap_in_progress")) and BUY_FIXED_SHARES == 0 and BUY_CASH_RATIO > 0.0) else 1.0
        if _wait_buy_retry_thaw(slot, avail, (exp_thaw * 0.95) / eff_cr, _trading_now_sec()):
            return

    tot_new, _, pos_ok = _get_pos_volumes_safe(BUY_CODE)
    if not DRY_RUN:
        has_live_b, ord_ok1 = _has_order_with_statuses_safe(BUY_CODE, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
        has_any_b, ord_ok2 = _has_order_with_statuses_safe(BUY_CODE, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
        if (not pos_ok) or (not ord_ok1) or (not ord_ok2):
            _log("WARN 查询柜台持仓/委托失败, 暂缓买单防重单: {0}".format(BUY_CODE))
            return
        swap_cfg_active = (
            (BUY_MODE != "TAIL_DIRECT" or is_1454_swap)
            and BUY_SWAP_INCREMENTAL
            and _has_swap_config()
            and (rolling_active or _G_STATE.get("swap_saw_old_pos") or _G_STATE.get("swap_prior_sold_today"))
        )
        if has_live_b:
            slot["sent"] = True
            slot["sent_ts"] = _trading_now_sec()
            rst = _inspect_buy_restart_state(BUY_CODE, BUY_TAG)
            if rst["ok"]:
                _apply_live_buy_rst_meta(slot, rst)
                prior_sh = rst["prior_sh"]
                prior_amt = rst["prior_amt"]
                live_p_sh = rst["live_partial_sh"]
                live_p_amt = rst["live_partial_amt"]
                cm = rst["live_rem_commit"]
                sh_m = rst["live_orig_sh"]
                if prior_sh > 0 and tot_new > (prior_sh + live_p_sh):
                    prior_sh = max(prior_sh, tot_new - live_p_sh)
                if swap_cfg_active:
                    slot["swap_in_progress"] = True
                    if prior_sh > 0 or prior_amt > 0.0:
                        _apply_swap_prior_to_slot(slot, prior_sh, prior_amt, rst["prior_batch_cnt"])
                if rst["live_is_chase"] or ((not swap_cfg_active) and prior_sh > 0):
                    slot["chase_used"] = True
                    slot["chase_mode"] = True
                    slot["pre_chase_filled"] = prior_sh
                    slot["filled_amt_acc"] = 0.0 if swap_cfg_active else prior_amt
                    slot["chase_rem_budget"] = live_p_amt + cm
                    if BUY_FIXED_SHARES > 0:
                        rem_f = max(0, int(BUY_FIXED_SHARES) - prior_sh)
                        slot["chase_rem_fixed"] = min(rem_f, sh_m) if (swap_cfg_active and sh_m > 0) else rem_f
                _restore_pre_bury_slot_on_adopt(slot, BUY_CODE, rst, tk=tk_buy, is_basket=False)
                if slot["committed_cash"] <= 0.0:
                    slot["committed_cash"] = prior_amt + live_p_amt + cm
                    slot["committed_cash_gross"] = prior_amt + live_p_amt + rst["live_rem_gross"]
            else:
                cm, lpx_m, sh_m = _inspect_live_buy_order_meta(BUY_CODE, BUY_TAG)
                if slot["committed_cash"] <= 0.0:
                    slot["committed_cash"] = cm
                    slot["committed_cash_gross"] = cm
                if slot["sent_limit_px"] <= 0.0 and lpx_m > 0.0:
                    slot["sent_limit_px"] = lpx_m
                    slot["pre_bury_px"] = lpx_m
                if slot["pre_bury_shares"] <= 0 and sh_m > 0:
                    slot["pre_bury_shares"] = sh_m
                if swap_cfg_active:
                    slot["swap_in_progress"] = True
            _log("柜台防重单接管在途买单: {0} 已有活跃买入委托, 保留撤单与状态监测".format(BUY_CODE))
            return
        if (not slot["chase_mode"]) and (not slot["swap_in_progress"]) and (has_any_b or tot_new > 0):
            if swap_cfg_active and has_any_b:
                rst = _inspect_buy_restart_state(BUY_CODE, BUY_TAG)
                if not rst["ok"]:
                    _log("WARN 查询柜台买入委托失败, 暂缓接管等待下秒重试: {0}".format(BUY_CODE))
                    return
                for k in rst["term_keys"]:
                    slot["handled_oids"][k] = True
                cum_sh_r = max(rst["prior_sh"], tot_new)
                pf_amt_r = rst["prior_amt"]
                _apply_swap_prior_to_slot(slot, cum_sh_r, pf_amt_r, rst["prior_batch_cnt"])
                slot["committed_cash"] = pf_amt_r
                slot["committed_cash_gross"] = pf_amt_r
                slot["swap_in_progress"] = True
                if rst["has_chase_tag"]:
                    slot["chase_used"] = True
            if not slot["swap_in_progress"]:
                slot["sent"] = True
                slot["done"] = True
                _log("柜台防重单拦截: {0} 今日已有买入委托或已持仓".format(BUY_CODE))
                return

    is_swap_rolling = rolling_active or bool(slot.get("swap_in_progress"))
    if is_swap_rolling and int(slot.get("swap_batch_cnt", 0)) >= 8:
        slot["done"] = True
        _log("边卖边买已达单日最大8批上限, 停止滚动加仓: {0}".format(BUY_CODE))
        return

    cum_filled_sh = int(slot.get("swap_filled_shares", 0))
    cum_filled_amt = _safe_nonneg_float(slot.get("swap_filled_amt"), 0.0)
    if (not slot["chase_mode"]) and is_swap_rolling and BUY_FIXED_SHARES > 0 and (
        cum_filled_sh >= int(BUY_FIXED_SHARES)
        or (_is_star_market(BUY_CODE) and cum_filled_sh > 0 and (int(BUY_FIXED_SHARES) - cum_filled_sh) < 200)
    ):
        slot["done"] = True
        _log("边卖边买已买满指定股数 {0}股(或科创板尾数不足200股), 停止滚动加仓: {1}".format(cum_filled_sh, BUY_CODE))
        return

    eff_avail_now = max(0.0, avail - _safe_nonneg_float(slot.get("dry_swap_spent"), 0.0)) if DRY_RUN else avail
    total_pool = avail if DRY_RUN else (avail + cum_filled_amt)
    allowed_tot = total_pool * BUY_CASH_RATIO
    if BUY_MAX_CASH > 0.0:
        allowed_tot = min(allowed_tot, BUY_MAX_CASH)
    spent_base = _safe_nonneg_float(slot.get("dry_swap_spent"), 0.0) if DRY_RUN else cum_filled_amt
    raw_rem_budget = max(0.0, allowed_tot - spent_base)
    rem_max_cash = max(0.0, BUY_MAX_CASH - spent_base) if BUY_MAX_CASH > 0.0 else 0.0
    if (not slot["chase_mode"]) and is_swap_rolling and BUY_MAX_CASH > 0.0 and rem_max_cash < 100.0:
        slot["done"] = True
        _log("边卖边买已用满上限BUY_MAX_CASH={0:.2f}, 停止滚动加仓: {1}".format(BUY_MAX_CASH, BUY_CODE))
        return
    rolling_rem_fixed = max(0, int(BUY_FIXED_SHARES) - cum_filled_sh) if (is_swap_rolling and BUY_FIXED_SHARES > 0) else 0

    if not slot["chase_mode"]:
        if rolling_active:
            if int(slot.get("swap_batch_cnt", 0)) == 0:
                init_bought_s = _safe_nonneg_float(_G_STATE.get("init_prior_bought_amt"), 0.0) + _safe_nonneg_float(_G_STATE.get("init_live_buy_commit"), 0.0)
                cur_pool_s = eff_avail_now if DRY_RUN else (eff_avail_now + cum_filled_amt)
                new_proceeds = (cur_pool_s - (_G_STATE["init_avail_cash"] + init_bought_s)) + _safe_nonneg_float(_G_STATE.get("init_prior_sold_amt"), 0.0)
                if new_proceeds < BUY_SWAP_MIN_SLICE_CASH - 1e-6:
                    if not _G_STATE["wait_swap_logged"]:
                        _G_STATE["wait_swap_logged"] = True
                        _log("边卖边买等待首笔回笼资金>=门槛{0:.2f}(当前回笼={1:.2f}): {2}".format(
                            BUY_SWAP_MIN_SLICE_CASH, max(0.0, new_proceeds), BUY_CODE))
                    return
            ratio_adj = BUY_CASH_RATIO if BUY_CASH_RATIO >= 0.95 else 0.995
            slice_gate = BUY_SWAP_MIN_SLICE_CASH * ratio_adj
            if BUY_MAX_CASH > 0.0:
                slice_gate = min(slice_gate, BUY_MAX_CASH * 0.95)
            if BUY_FIXED_SHARES == 0 and (raw_rem_budget < slice_gate - 1e-6 or eff_avail_now < slice_gate - 1e-6):
                return
            if BUY_FIXED_SHARES > 0 and eff_avail_now < BUY_SWAP_MIN_SLICE_CASH - 1e-6:
                return
            slot["swap_in_progress"] = True
        elif slot.get("swap_in_progress") and fully_cleared:
            ratio_adj = BUY_CASH_RATIO if BUY_CASH_RATIO >= 0.95 else 0.995
            final_gate = min(BUY_SWAP_MIN_SLICE_CASH, 5000.0) * ratio_adj
            if BUY_MAX_CASH > 0.0:
                final_gate = min(final_gate, BUY_MAX_CASH * 0.95)
            if (BUY_FIXED_SHARES == 0 and (raw_rem_budget < final_gate - 1e-6 or eff_avail_now < final_gate - 1e-6)) or (
                BUY_FIXED_SHARES > 0 and eff_avail_now < 100.0
            ):
                slot["done"] = True
                _log("[SWAP_MS] 旧仓清零后余款({0:.2f})低于收尾门槛({1:.2f}), 锁定换仓完成: {2}".format(
                    min(raw_rem_budget, eff_avail_now), final_gate, BUY_CODE))
                _append_swap_ms_log({
                    "event": "swap_rem_below_gate",
                    "code": BUY_CODE,
                    "order_id": "",
                    "traded_vol": 0,
                    "traded_px": 0.0,
                    "available": eff_avail_now,
                    "delta_ms": _swap_delta_ms(_G_STATE),
                    "dry_run": DRY_RUN,
                })
                return
        else:
            min_cash = _effective_min_cash()
            if avail < min_cash:
                if not _G_STATE["wait_cash_logged"]:
                    _G_STATE["wait_cash_logged"] = True
                    _log("等待资金到位: 可用资金={0:.2f} < 门槛 {1:.2f}, 暂不买入 {2}".format(
                        avail, min_cash, BUY_CODE))
                return

    if BUY_MODE == "OPEN_DIRECT":
        if slot["chase_mode"]:
            stopped_ch, eff_avail, eff_max_c = _prepare_single_chase_budget(slot, avail, tot_new, is_swap_rolling)
            if stopped_ch:
                return
            ch_fixed = 0 if is_swap_rolling else slot["chase_rem_fixed"]
            ch_roll_fixed = slot["chase_rem_fixed"] if (is_swap_rolling and BUY_FIXED_SHARES > 0) else 0
            ok_ch = _execute_open_direct_for_slot(
                ContextInfo, slot, BUY_CODE, BUY_OPEN_REF_PX, BUY_LIMIT_PX,
                BUY_OPEN_MAX_CHASE_PCT, eff_avail, 1.0, eff_max_c, ch_fixed, hhmmss, tk_buy, "双保险补追",
                theoretical_cap=slot["chase_rem_budget"],
                strict_no_pullback=is_swap_rolling, rolling_rem_fixed=ch_roll_fixed
            )
            if (not ok_ch) and is_swap_rolling and isinstance(tk_buy, dict):
                lim_ch = _calc_cage_buy_px(tk_buy, BUY_LIMIT_PX)
                if _should_stop_chase_on_zero_shares(BUY_CODE, eff_avail, lim_ch, eff_max_c, ch_fixed, slot["chase_rem_budget"]):
                    _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
                elif BUY_FIXED_SHARES > 0 and BUY_OPEN_REF_PX > 0.0 and slot["send_err_cnt"] < 5 and (
                    slot["send_err_cnt"] == 0 or (_elapsed_sec_safe(slot, "last_err_ts", _trading_now_sec()) >= 2)
                ):
                    eff_lim_od = _resolve_eff_zt_cap(BUY_CODE, BUY_LIMIT_PX, tk_buy)
                    ask1_od = _first_pos(tk_buy.get("askPrice"), 0.0) or _safe_pos_float(tk_buy.get("lastPrice"), 0.0)
                    max_ok_od = _round2(BUY_OPEN_REF_PX * (1.0 + BUY_OPEN_MAX_CHASE_PCT / 100.0))
                    if ask1_od > 0.0 and ask1_od <= max_ok_od and (not _is_sealed_zt(tk_buy, eff_lim_od)):
                        _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
        elif is_swap_rolling:
            if not isinstance(tk_buy, dict):
                return
            est_px = _first_pos(tk_buy.get("askPrice"), 0.0) or _safe_pos_float(tk_buy.get("lastPrice"), 0.0)
            if est_px <= 0.0:
                return
            if BUY_MAX_CASH > 0.0 and rem_max_cash < 100.0:
                slot["done"] = True
                return
            cap_arg = raw_rem_budget if BUY_FIXED_SHARES == 0 else rem_max_cash
            ok_od = _execute_open_direct_for_slot(
                ContextInfo, slot, BUY_CODE, BUY_OPEN_REF_PX, BUY_LIMIT_PX,
                BUY_OPEN_MAX_CHASE_PCT, eff_avail_now, 1.0, cap_arg, 0, hhmmss, tk_buy,
                "边卖边买#{0}".format(int(slot.get("swap_batch_cnt", 0)) + 1),
                strict_no_pullback=True, rolling_rem_fixed=rolling_rem_fixed
            )
            if ok_od:
                slot["pre_bury_shares"] = 0
                slot["pre_bury_budget"] = 0.0
                if fully_cleared:
                    slot["swap_final_sent"] = True
                if DRY_RUN:
                    _finalize_dry_swap_batch(slot, fully_cleared, _safe_nonneg_float(slot.get("committed_cash"), 0.0))
            elif fully_cleared and slot.get("swap_in_progress"):
                lim_chk = _calc_cage_buy_px(tk_buy, BUY_LIMIT_PX)
                sh_chk, _ = _calc_buy_shares(BUY_CODE, eff_avail_now, lim_chk, 1.0, cap_arg, 0)
                if rolling_rem_fixed > 0 and sh_chk > 0:
                    sh_chk = _cap_rolling_fixed_shares(BUY_CODE, sh_chk, rolling_rem_fixed)
                if sh_chk <= 0:
                    slot["done"] = True
        else:
            _execute_open_direct_for_slot(
                ContextInfo, slot, BUY_CODE, BUY_OPEN_REF_PX, BUY_LIMIT_PX,
                BUY_OPEN_MAX_CHASE_PCT, avail, BUY_CASH_RATIO, BUY_MAX_CASH, BUY_FIXED_SHARES, hhmmss, tk_buy, "直买",
                strict_no_pullback=bool(_has_swap_config() and _G_STATE.get("swap_saw_old_pos"))
            )
    elif BUY_MODE == "BREAKOUT":
        if slot["send_err_cnt"] >= 5:
            return
        if slot["send_err_cnt"] > 0 and (_elapsed_sec_safe(slot, "last_err_ts", _trading_now_sec()) < 2):
            return
        if BUY_TRIGGER_PX <= 0.0:
            if not slot["ref_warned"]:
                slot["ref_warned"] = True
                _log("SKIP BREAKOUT {0}: BUY_TRIGGER_PX<=0 无效".format(BUY_CODE))
            return
        tk = tk_buy
        if not tk:
            ticks = _get_ticks_safe(ContextInfo, [BUY_CODE])
            tk = _get_fresh_tick_or_none(ticks, BUY_CODE)
            if not tk:
                return
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        if last_px <= 0.0:
            return
        if last_px >= BUY_TRIGGER_PX:
            eff_lim = _resolve_eff_zt_cap(BUY_CODE, BUY_LIMIT_PX, tk)
            if is_swap_rolling and _is_sealed_zt(tk, eff_lim):
                if not slot["skip_warned"]:
                    slot["skip_warned"] = True
                    _log("边卖边买突破标的已封死涨停, 停止追加买入: {0}".format(BUY_CODE))
                return
            cage_px = _calc_cage_buy_px(tk, eff_lim)
            if slot["chase_mode"]:
                stopped_ch, eff_avail, eff_max_c = _prepare_single_chase_budget(slot, avail, tot_new, is_swap_rolling)
                if stopped_ch:
                    return
                ch_fixed_bk = 0 if is_swap_rolling else slot["chase_rem_fixed"]
                shares, msg = _calc_buy_shares(BUY_CODE, eff_avail, cage_px, 1.0, eff_max_c, ch_fixed_bk)
                if is_swap_rolling and BUY_FIXED_SHARES > 0 and shares > 0:
                    shares = _cap_rolling_fixed_shares(BUY_CODE, shares, slot["chase_rem_fixed"])
                if shares <= 0:
                    if not slot["skip_warned"]:
                        slot["skip_warned"] = True
                        _log("SKIP 突破补追 {0}: {1}".format(BUY_CODE, msg))
                    if _should_stop_chase_on_zero_shares(
                        BUY_CODE, eff_avail, cage_px, eff_max_c, ch_fixed_bk, slot["chase_rem_budget"]
                    ):
                        if is_swap_rolling:
                            _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
                        else:
                            slot["done"] = True
                    elif is_swap_rolling and BUY_FIXED_SHARES > 0:
                        _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
                    return
                ask1_now = _first_pos(tk.get("askPrice"), 0.0) or last_px
                _log("突破补追触发! {0} last={1:.2f}>={2:.2f} ask1={3:.2f} | 笼子买价={4:.2f} 股数={5}".format(
                    BUY_CODE, last_px, BUY_TRIGGER_PX, ask1_now, cage_px, shares))
                base_c = _slot_batch_base_amt(slot)
                if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                               "突破穿价单次补追(ask1={0:.2f}>原限价{1:.2f})".format(ask1_now, slot["sent_limit_px"]),
                               tag=BUY_CHASE_TAG):
                    _record_buy_order_sent(slot, cage_px, shares, base_c)
                    slot["limit_px"] = eff_lim
                else:
                    _record_buy_send_err(slot, BUY_CODE)
            elif is_swap_rolling:
                if BUY_MAX_CASH > 0.0 and rem_max_cash < 100.0:
                    slot["done"] = True
                    return
                cap_arg = raw_rem_budget if BUY_FIXED_SHARES == 0 else rem_max_cash
                shares, msg = _calc_buy_shares(BUY_CODE, eff_avail_now, cage_px, 1.0, cap_arg, 0)
                if rolling_rem_fixed > 0 and shares > 0:
                    shares = _cap_rolling_fixed_shares(BUY_CODE, shares, rolling_rem_fixed)
                if shares <= 0:
                    if not slot["skip_warned"]:
                        slot["skip_warned"] = True
                        _log("SKIP 边卖边买BREAKOUT {0}: {1}".format(BUY_CODE, msg))
                    if fully_cleared and slot.get("swap_in_progress"):
                        slot["done"] = True
                    return
                bnum = int(slot.get("swap_batch_cnt", 0)) + 1
                _log("边卖边买突破触发#{0}! {1} last={2:.2f}>={3:.2f} | 可用={4:.2f} 笼子买价={5:.2f} 股数={6}".format(
                    bnum, BUY_CODE, last_px, BUY_TRIGGER_PX, eff_avail_now, cage_px, shares))
                eff_b_bk = min(eff_avail_now, cap_arg) if cap_arg > 0.0 else eff_avail_now
                if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                               "边卖边买#{0}盘中突破2%笼子扫板 last={1:.2f}>={2:.2f}".format(bnum, last_px, BUY_TRIGGER_PX),
                               tag=BUY_TAG):
                    _record_buy_order_sent(slot, cage_px, shares, slot["swap_batch_amt_base"])
                    slot["pre_bury_shares"] = shares
                    slot["pre_bury_budget"] = eff_b_bk
                    slot["limit_px"] = eff_lim
                    if fully_cleared:
                        slot["swap_final_sent"] = True
                    if DRY_RUN:
                        _finalize_dry_swap_batch(slot, fully_cleared, float(shares) * cage_px)
                else:
                    _record_buy_send_err(slot, BUY_CODE)
            else:
                shares, msg = _calc_buy_shares(BUY_CODE, avail, cage_px, BUY_CASH_RATIO, BUY_MAX_CASH, BUY_FIXED_SHARES)
                if shares <= 0:
                    if not slot["skip_warned"]:
                        slot["skip_warned"] = True
                        _log("SKIP BREAKOUT {0}: {1}".format(BUY_CODE, msg))
                    return
                eff_cr_bk = 1.0 if BUY_FIXED_SHARES > 0 else min(1.0, _safe_pos_float(BUY_CASH_RATIO, 1.0))
                eff_budget_bk = _safe_pos_float(avail, 0.0) * eff_cr_bk
                if _safe_pos_float(BUY_MAX_CASH, 0.0) > 0.0:
                    eff_budget_bk = min(eff_budget_bk, _safe_pos_float(BUY_MAX_CASH, 0.0))
                _log("突破触发! {0} last={1:.2f}>={2:.2f} | 可用={3:.2f} 笼子顶格买价={4:.2f} 股数={5}".format(
                    BUY_CODE, last_px, BUY_TRIGGER_PX, avail, cage_px, shares))
                if _send_order(ContextInfo, True, BUY_CODE, cage_px, shares,
                               "盘中突破2%笼子顶格扫板 last={0:.2f}>={1:.2f}".format(last_px, BUY_TRIGGER_PX),
                               tag=BUY_TAG):
                    _record_buy_order_sent(slot, cage_px, shares, 0.0)
                    slot["pre_bury_shares"] = shares
                    slot["pre_bury_budget"] = eff_budget_bk
                    slot["limit_px"] = eff_lim
                else:
                    _record_buy_send_err(slot, BUY_CODE)
    elif BUY_MODE == "TAIL_DIRECT":
        if slot["send_err_cnt"] >= 5:
            return
        if slot["send_err_cnt"] > 0 and (_elapsed_sec_safe(slot, "last_err_ts", _trading_now_sec()) < 2):
            return
        if (not slot["chase_mode"]) and (not is_1454_swap):
            empty_ok, empty_reason = _is_broker_account_empty_safe()
            if not empty_ok:
                is_transient_emp = (
                    empty_reason in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                    or empty_reason.startswith("EXC:")
                    or empty_reason.startswith("HAS_ACTIVE_ORD:")
                )
                if slot.get("skip_warned_key") != empty_reason:
                    slot["skip_warned_key"] = empty_reason
                    _log("SKIP TAIL_DIRECT {0}: 账户核验未通过({1}){2}".format(
                        BUY_CODE, empty_reason, ", 下秒重试" if is_transient_emp else ", 严禁双仓!"))
                if not is_transient_emp:
                    _finalize_buy_slot_stop(slot, "canceled", stock_code=BUY_CODE)
                return
        if BUY_OPEN_REF_PX <= 0.0:
            if not slot["ref_warned"]:
                slot["ref_warned"] = True
                _log("SKIP TAIL_DIRECT {0}: BUY_OPEN_REF_PX<=0 无效".format(BUY_CODE))
            return
        tk = tk_buy
        if not isinstance(tk, dict):
            return
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        if last_px <= 0.0:
            return
        eff_lim = _resolve_eff_zt_cap(BUY_CODE, BUY_LIMIT_PX, tk)
        if _is_sealed_zt(tk, eff_lim):
            if slot.get("skip_warned_key") != "ZT":
                slot["skip_warned_key"] = "ZT"
                _log("SKIP TAIL_DIRECT {0}: 尾盘已封涨停不买".format(BUY_CODE))
            return
        pre_c = _safe_pos_float(tk.get("lastClose"), 0.0)
        if pre_c <= 0.0 and BUY_LIMIT_PX > 0.0:
            pre_c = _round2(BUY_LIMIT_PX / 1.10)
        if pre_c <= 0.0:
            if slot.get("skip_warned_key") != "NO_PREC":
                slot["skip_warned_key"] = "NO_PREC"
                _log("WARN TAIL_DIRECT {0}: 缺昨收价(lastClose<=0), 暂缓等待有效盘口".format(BUY_CODE))
            return
        dt_fl = _calc_dt_px(BUY_CODE, pre_c)
        if dt_fl > 0.0 and last_px <= dt_fl + 0.005:
            if slot.get("skip_warned_key") != "DT":
                slot["skip_warned_key"] = "DT"
                _log("SKIP TAIL_DIRECT {0}: 尾盘触跌停({1:.2f}<={2:.2f})不买".format(BUY_CODE, last_px, dt_fl))
            return
        if last_px >= pre_c:
            if slot.get("skip_warned_key") != "RED":
                slot["skip_warned_key"] = "RED"
                _log("SKIP TAIL_DIRECT {0}: 尾盘已翻红(last={1:.2f}>=pre={2:.2f})不买".format(BUY_CODE, last_px, pre_c))
            return
        max_chase = BUY_OPEN_MAX_CHASE_PCT if BUY_OPEN_MAX_CHASE_PCT >= 0.0 else 1.5
        ask1 = _first_pos(tk.get("askPrice"), 0.0) or _first_pos(tk.get("bidPrice"), 0.0) or last_px
        max_ok = min(_round2(BUY_OPEN_REF_PX * (1.0 + max_chase / 100.0)), _round2(pre_c - 0.01))
        if ask1 > max_ok + 0.005:
            if slot.get("skip_warned_key") != "CHASE_CAP":
                slot["skip_warned_key"] = "CHASE_CAP"
                _log("SKIP TAIL_DIRECT {0}: ask1={1:.2f}>尾盘追价上限{2:.2f}".format(BUY_CODE, ask1, max_ok))
            return
        if hhmmss >= 145700:
            lim_px = min(max_ok, _round2(eff_lim)) if eff_lim > 0.0 else max_ok
        else:
            lim_px = min(max_ok, _calc_cage_buy_px(tk, eff_lim))
        if slot["chase_mode"]:
            stopped_ch, eff_avail, eff_max_c = _prepare_single_chase_budget(slot, avail, tot_new, is_swap_rolling)
            if stopped_ch:
                return
            ch_fixed_td = 0 if is_swap_rolling else slot["chase_rem_fixed"]
            shares, msg = _calc_buy_shares(BUY_CODE, eff_avail, lim_px, 1.0, eff_max_c, ch_fixed_td)
            if is_swap_rolling and BUY_FIXED_SHARES > 0 and shares > 0:
                shares = _cap_rolling_fixed_shares(BUY_CODE, shares, slot["chase_rem_fixed"])
            if shares <= 0:
                if _should_stop_chase_on_zero_shares(BUY_CODE, eff_avail, lim_px, eff_max_c, ch_fixed_td, slot["chase_rem_budget"]):
                    _complete_buy_batch_or_finish(slot, BUY_CODE, tot_new, _trading_now_sec(), is_basket=False)
                return
            _log("独立四板尾盘补追触发! {0} last={1:.2f} ask1={2:.2f} | 限价={3:.2f} 股数={4}".format(
                BUY_CODE, last_px, ask1, lim_px, shares))
            if _send_order(ContextInfo, True, BUY_CODE, lim_px, shares,
                           "14:55独立四板尾盘补追 last={0:.2f}".format(last_px), tag=BUY_CHASE_TAG):
                _record_buy_order_sent(slot, lim_px, shares, _slot_batch_base_amt(slot))
                slot["limit_px"] = eff_lim
            else:
                _record_buy_send_err(slot, BUY_CODE)
            return
        if is_swap_rolling:
            if BUY_MAX_CASH > 0.0 and rem_max_cash < 100.0:
                slot["done"] = True
                return
            cap_arg_td = raw_rem_budget if BUY_FIXED_SHARES == 0 else rem_max_cash
            shares, msg = _calc_buy_shares(BUY_CODE, eff_avail_now, lim_px, 1.0, cap_arg_td, 0)
            if rolling_rem_fixed > 0 and shares > 0:
                shares = _cap_rolling_fixed_shares(BUY_CODE, shares, rolling_rem_fixed)
            if shares <= 0:
                if slot.get("skip_warned_key") != "ZERO_SH_SWAP":
                    slot["skip_warned_key"] = "ZERO_SH_SWAP"
                    _log("SKIP 边卖边买TAIL_DIRECT {0}: {1}".format(BUY_CODE, msg))
                if fully_cleared and slot.get("swap_in_progress"):
                    slot["done"] = True
                return
            bnum_td = int(slot.get("swap_batch_cnt", 0)) + 1
            eff_b_td = min(eff_avail_now, cap_arg_td) if cap_arg_td > 0.0 else eff_avail_now
            _log("14:55尾盘联动换仓买入#{0}! {1} last={2:.2f} ask1={3:.2f} | 可用={4:.2f} 限价={5:.2f} 股数={6}".format(
                bnum_td, BUY_CODE, last_px, ask1, eff_avail_now, lim_px, shares))
            if _send_order(ContextInfo, True, BUY_CODE, lim_px, shares,
                           "14:55独立四板尾盘联动换仓#{0} last={1:.2f}".format(bnum_td, last_px), tag=BUY_TAG):
                _record_buy_order_sent(slot, lim_px, shares, slot["swap_batch_amt_base"])
                slot["pre_bury_shares"] = shares
                slot["pre_bury_budget"] = eff_b_td
                slot["limit_px"] = eff_lim
                if fully_cleared:
                    slot["swap_final_sent"] = True
                if DRY_RUN:
                    _finalize_dry_swap_batch(slot, fully_cleared, float(shares) * lim_px)
            else:
                _record_buy_send_err(slot, BUY_CODE)
            return
        shares, msg = _calc_buy_shares(BUY_CODE, avail, lim_px, BUY_CASH_RATIO, BUY_MAX_CASH, BUY_FIXED_SHARES)
        if shares <= 0:
            if slot.get("skip_warned_key") != "ZERO_SH":
                slot["skip_warned_key"] = "ZERO_SH"
                _log("SKIP TAIL_DIRECT {0}: {1}".format(BUY_CODE, msg))
            return
        eff_cr_td = 1.0 if BUY_FIXED_SHARES > 0 else min(1.0, _safe_pos_float(BUY_CASH_RATIO, 1.0))
        eff_budget_td = _safe_pos_float(avail, 0.0) * eff_cr_td
        if _safe_pos_float(BUY_MAX_CASH, 0.0) > 0.0:
            eff_budget_td = min(eff_budget_td, _safe_pos_float(BUY_MAX_CASH, 0.0))
        _log("独立四板尾盘直买触发! {0} last={1:.2f} ask1={2:.2f} | 限价={3:.2f} 股数={4}".format(
            BUY_CODE, last_px, ask1, lim_px, shares))
        if _send_order(ContextInfo, True, BUY_CODE, lim_px, shares,
                       "14:55独立四板空仓尾盘直买 last={0:.2f}".format(last_px), tag=BUY_TAG):
            _record_buy_order_sent(slot, lim_px, shares, 0.0)
            slot["pre_bury_shares"] = shares
            slot["pre_bury_budget"] = eff_budget_td
            slot["limit_px"] = eff_lim
        else:
            _record_buy_send_err(slot, BUY_CODE)


def _check_buy_basket(ContextInfo, hhmmss, cancel_hhmm):
    """P0.6+R2+R4: V23.0 第8策略反攻 Top 3 等权 1/N 并行独立状态机买入"""
    codes = _dedup_nonempty_codes(BUY_BASKET)
    if not codes:
        return

    raw_ticks = _get_ticks_safe(ContextInfo, codes) if hhmmss >= 92530 else {}
    ticks = {}
    for code in codes:
        tk_item = _get_fresh_tick_or_none(raw_ticks, code)
        if tk_item:
            ticks[code] = tk_item
    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        _check_buy_slot_health(ContextInfo, slot, code, hhmmss, cancel_hhmm, tk=_get_tick_dict(ticks, code), is_basket=True)
        if (not slot["sent"]) and (not slot["chase_pending"]) and (not slot["canceled"]) and (not slot["done"]) and hhmmss >= cancel_hhmm * 100:
            _try_cancel_timeout_buy(ContextInfo, slot, code, cancel_hhmm, hhmmss, "反攻篮子")

    if hhmmss >= cancel_hhmm * 100:
        return
    gate_open_b, fully_cleared_b, rolling_b = _evaluate_swap_gate(ContextInfo, hhmmss, None)
    if not gate_open_b:
        return
    if (not BUY_OPEN_PRE_BURY) and hhmmss < 93000:
        return
    has_prior_basket_swap = False
    if BUY_SWAP_INCREMENTAL and _has_swap_config() and (_G_STATE.get("swap_saw_old_pos") or _G_STATE.get("swap_prior_sold_today")):
        if any(_get_buy_slot(c, is_basket=True).get("swap_in_progress") for c in codes):
            has_prior_basket_swap = True
        elif not DRY_RUN:
            for c_chk in codes:
                has_ab_chk, ok_ab_chk = _has_order_with_statuses_safe(c_chk, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
                if not ok_ab_chk:
                    _log("WARN 查询柜台篮子换仓状态失败, 暂缓买入等待下秒重试: {0}".format(c_chk))
                    return
                if has_ab_chk:
                    has_prior_basket_swap = True
                    break
    if rolling_b or has_prior_basket_swap:
        _check_buy_basket_rolling(ContextInfo, codes, ticks, hhmmss, fully_cleared_b, rolling_b)
        return

    rem_legs = 0
    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        if (not DRY_RUN) and (not _is_buy_slot_busy(slot)):
            tot_new, _, pos_ok = _get_pos_volumes_safe(code)
            has_live_b, ord_ok1 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
            has_any_b, ord_ok2 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
            if (not pos_ok) or (not ord_ok1) or (not ord_ok2):
                _log("WARN 查询柜台持仓/委托失败, 暂缓篮子买入防重单: {0}".format(code))
                return
            if has_live_b:
                rst = _inspect_buy_restart_state(code, BUY_TAG)
                if not rst["ok"]:
                    ok_pf, _pf_sh, pf_amt, _pf_tks = _inspect_buy_filled_progress(code, BUY_TAG)
                    if not ok_pf:
                        _log("WARN 查询柜台在途买单明细失败, 暂缓篮子接管等待下秒重试: {0}".format(code))
                        return
                else:
                    ok_pf, pf_amt = True, 0.0
                slot["sent"] = True
                slot["sent_ts"] = _trading_now_sec()
                if rst["ok"]:
                    _apply_live_buy_rst_meta(slot, rst)
                    if slot["committed_cash"] <= 0.0:
                        slot["committed_cash"] = rst["live_rem_commit"]
                        slot["committed_cash_gross"] = rst["live_rem_gross"]
                    pf_tot_b = rst["prior_amt"] + rst["live_partial_amt"]
                    if pf_tot_b > 0.0:
                        slot["pre_filled_amt"] = pf_tot_b
                        slot["pre_filled_reconciled"] = 0.0
                    _apply_basket_live_chase_from_rst(slot, rst, rst["prior_sh"])
                    _restore_pre_bury_slot_on_adopt(slot, code, rst, tk=_get_tick_dict(ticks, code), is_basket=True)
                else:
                    if slot["committed_cash"] <= 0.0:
                        slot["committed_cash"] = _inspect_live_buy_commit_cash(code, BUY_TAG)
                        slot["committed_cash_gross"] = slot["committed_cash"]
                    if ok_pf and pf_amt > 0.0:
                        slot["pre_filled_amt"] = pf_amt
                        slot["pre_filled_reconciled"] = 0.0
                _log("柜台防重单接管篮子在途买单: {0} 已有活跃委托".format(code))
            elif (not slot["chase_mode"]) and (has_any_b or tot_new > 0):
                if has_any_b:
                    ok_pf, _pf_sh, pf_amt, pf_tks = _inspect_buy_filled_progress(code, BUY_TAG)
                    if not ok_pf:
                        _log("WARN 查询柜台已成金额失败, 暂缓篮子防重单锁定等待下秒重试: {0}".format(code))
                        return
                    if pf_amt > 0.0:
                        slot["pre_filled_amt"] = pf_amt
                        slot["pre_filled_reconciled"] = 0.0
                    for k_b in pf_tks:
                        slot["handled_oids"][k_b] = True
                slot["sent"] = True
                slot["done"] = True
                _log("柜台防重单拦截(篮子): {0} 今日已有买入委托或已持仓".format(code))
        if not (slot["sent"] or slot["done"] or slot["canceled"] or slot["chase_pending"] or slot["chase_mode"]):
            rem_legs += 1

    if (not DRY_RUN) and _G_STATE["basket_ref_avail"] <= 0.0 and rem_legs == 0:
        adopted_commit = 0.0
        any_live_zero = False
        for c in codes:
            sl_a = _get_buy_slot(c, is_basket=True)
            if _is_buy_slot_committed(sl_a):
                cc_a = _safe_nonneg_float(sl_a.get("committed_cash"), 0.0)
                if cc_a <= 0.0 and (not sl_a["done"]):
                    any_live_zero = True
                adopted_commit += cc_a
        if adopted_commit > 0.0 and (not any_live_zero):
            _G_STATE["basket_ref_avail"] = _get_avail_cash() + adopted_commit

    has_actionable = any(not _is_buy_slot_busy(_get_buy_slot(c, is_basket=True)) for c in codes)
    if not has_actionable:
        return

    avail = _get_avail_cash()
    min_cash = _effective_min_cash()
    now_tb = _trading_now_sec()
    if _G_STATE["basket_total_budget"] <= 0.0 and rem_legs > 0:
        if not DRY_RUN:
            tot_thaw_need = 0.0
            thaw_slots = []
            for c in codes:
                sl_t = _get_buy_slot(c, is_basket=True)
                if (not sl_t["sent"]) and (not sl_t["done"]) and (not sl_t["canceled"]) and (not sl_t["chase_pending"]):
                    tn = _safe_pos_float(sl_t.get("retry_thaw_need"), 0.0)
                    if tn > 0.0:
                        if BUY_MAX_CASH > 0.0:
                            tn = min(tn, BUY_MAX_CASH / float(len(codes)))
                        tot_thaw_need += tn
                        thaw_slots.append(sl_t)
            if tot_thaw_need > 0.0:
                if avail < tot_thaw_need * 0.95:
                    waiting_any = False
                    for sl_t in thaw_slots:
                        if int(sl_t.get("retry_thaw_ts", 0)) == 0:
                            sl_t["retry_thaw_ts"] = now_tb
                            waiting_any = True
                        elif _elapsed_sec_safe(sl_t, "retry_thaw_ts", now_tb) < 5:
                            waiting_any = True
                    if waiting_any:
                        return
                for sl_t in thaw_slots:
                    sl_t["retry_thaw_need"] = 0.0
                    sl_t["retry_thaw_ts"] = 0
        eff_min = min_cash * (float(rem_legs) / float(len(codes)))
        if avail < eff_min:
            if not _G_STATE["wait_cash_logged"]:
                _G_STATE["wait_cash_logged"] = True
                _log("反攻篮子等待资金到位: 可用资金={0:.2f} < 门槛 {1:.2f}".format(avail, eff_min))
            return
        already_committed = 0.0
        pre_filled_sum = 0.0
        for os_slot in _G_STATE["buy_basket"].values():
            if _is_buy_slot_committed(os_slot):
                already_committed += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
                pre_filled_sum += _safe_nonneg_float(os_slot.get("pre_filled_amt"), 0.0)
        if _G_STATE["basket_ref_avail"] <= 0.0:
            _G_STATE["basket_ref_avail"] = avail + already_committed
        orig_pool = _G_STATE["basket_ref_avail"] + pre_filled_sum
        target_pool = max(0.0, orig_pool * BUY_CASH_RATIO - already_committed - pre_filled_sum)
        if already_committed > 0.0 or pre_filled_sum > 0.0:
            cap_equal = orig_pool * BUY_CASH_RATIO * (float(rem_legs) / float(len(codes)))
            target_pool = min(target_pool, cap_equal)
        base_budget = min(avail, target_pool)
        if BUY_MAX_CASH > 0.0:
            cap_rem = BUY_MAX_CASH * (float(rem_legs) / float(len(codes)))
            base_budget = min(base_budget, cap_rem)
        _G_STATE["basket_total_budget"] = base_budget * (float(len(codes)) / float(rem_legs))

    slot_budget = _G_STATE["basket_total_budget"] / float(len(codes))

    for code in codes:
        slot = _get_buy_slot(code, is_basket=True)
        if _is_buy_slot_busy(slot):
            continue

        cur_avail = _get_avail_cash()
        other_committed = 0.0
        for oc, os_slot in _G_STATE["buy_basket"].items():
            if oc != code and _is_buy_slot_committed(os_slot):
                other_committed += _safe_nonneg_float(os_slot.get("committed_cash"), 0.0)
        ref_avail = _G_STATE["basket_ref_avail"] if _G_STATE["basket_ref_avail"] > 0.0 else cur_avail
        async_avail = max(0.0, ref_avail - other_committed)
        leg_cap = slot["chase_rem_budget"] if (slot["chase_mode"] and slot["chase_rem_budget"] > 0.0) else slot_budget
        if (not DRY_RUN) and _safe_pos_float(slot.get("retry_thaw_need"), 0.0) > 0.0:
            exp_leg_thaw = min(leg_cap, async_avail, slot["retry_thaw_need"])
            if _wait_buy_retry_thaw(slot, cur_avail, exp_leg_thaw * 0.95, now_tb):
                continue
        eff_avail = min(cur_avail, async_avail)
        eff_cash = min(leg_cap, eff_avail)

        open_ref, zt_px = _resolve_basket_buy_ref(code)
        tk = _get_tick_dict(ticks, code)
        _execute_open_direct_for_slot(
            ContextInfo, slot, code, open_ref, zt_px, BUY_BASKET_MAX_CHASE_PCT,
            eff_cash, 1.0, leg_cap, 0, hhmmss, tk, "反攻篮子",
            theoretical_cap=leg_cap
        )


def _drain_pending_freeze_via_drop(codes, exclude_code, drop_amt, frozen_infl, cleared_c6s, require_post_thresh=False):
    """扣除他单增量冻结后, 按可用资金骤降回溯核销同波他腿的 cash_freeze_pending 标记"""
    if drop_amt > 1.0:
        _kn, _ot, _ok = _calc_basket_frozen_breakdown(codes)
        if _ok:
            _prev_ot = _safe_nonneg_float(_G_STATE.get("basket_last_other_ord_frz"), _ot)
            drop_amt = max(0.0, drop_amt - max(0.0, _ot - _prev_ot))
            _G_STATE["basket_last_other_ord_frz"] = _ot
    if (not require_post_thresh) or (drop_amt > 1.0):
        for cp_leg in codes:
            if cp_leg == exclude_code:
                continue
            slp = _get_buy_slot(cp_leg, is_basket=True)
            if slp.get("cash_freeze_pending") and drop_amt > 0.0:
                pfap = _safe_nonneg_float(slp.get("pending_freeze_amt"), 0.0)
                if drop_amt >= pfap * 0.5:
                    drop_amt = max(0.0, drop_amt - pfap)
                    _reset_buy_cash_freeze_state(slp)
                    c6_p = _code6(cp_leg)
                    if c6_p:
                        cleared_c6s.add(c6_p)
                    frozen_infl += max(0.0, _safe_nonneg_float(slp.get("committed_cash"), 0.0) - _slot_batch_base_amt(slp))
    return frozen_infl


def _check_buy_basket_rolling(ContextInfo, codes, ticks, hhmmss, fully_cleared, rolling_active):
    """v2.4 边卖边买篮子滚动追加模式: 非重叠腿按1/N等权随回笼资金滚动买入, 重叠腿严格等旧仓清零"""
    if hhmmss < 93000:
        return
    for code_pre in codes:
        sl_pre = _get_buy_slot(code_pre, is_basket=True)
        if sl_pre["done"] or sl_pre["canceled"] or (not (sl_pre["sent"] or sl_pre["chase_pending"])):
            _reset_buy_cash_freeze_state(sl_pre)

    avail, frozen_q, avail_ok = _get_avail_and_frozen_safe()
    if avail_ok:
        _G_STATE["last_avail_cash"] = avail

    has_any_pending_frz = _has_any_pending_freeze(codes)
    cur_sold_tot = 0.0
    sold_tot_ok = False
    rem_frz_q = None
    now_dt_frz = datetime.now()
    known_nonpend_frz = 0.0
    other_ord_frz = 0.0
    known_pi_slack = 0.0
    other_pi_slack = 0.0
    cur_base_map = {}
    frz_brk_ok = False
    opaque_pre_shrink = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
    catchup_lag_amt = 0.0
    catchup_lag_fee = 0.0
    raw_rem_with_opaque = None
    if not DRY_RUN:
        known_nonpend_frz, other_ord_frz, known_pi_slack, other_pi_slack, cur_base_map, frz_brk_ok = _calc_basket_frozen_breakdown_ex(codes)
    defer_nopend_reset = False
    if (not DRY_RUN) and (frozen_q is not None) and (not has_any_pending_frz) and frz_brk_ok and (opaque_pre_shrink > 0.0):
        cu_pre = _G_STATE.get("basket_frz_catchup_c6s")
        ref_pre = _G_STATE.get("basket_frz_ref_base_map")
        if isinstance(cu_pre, set) and cu_pre and (frozen_q + 1.0 < known_nonpend_frz + other_ord_frz + opaque_pre_shrink):
            cu_m_pre, cu_ok_pre = _collect_live_buy_order_c6_map(cu_pre)
            ref_pre_chk = ref_pre if isinstance(ref_pre, dict) else {}
            if not cu_ok_pre:
                defer_nopend_reset = True
            else:
                still_pre = set()
                for ok_p, c6_p in cu_m_pre.items():
                    if ok_p in cur_base_map:
                        still_pre.add(c6_p)
                        if ok_p not in ref_pre_chk:
                            defer_nopend_reset = True
                if not defer_nopend_reset:
                    _G_STATE["basket_frz_catchup_c6s"] = still_pre
    if not has_any_pending_frz:
        _G_STATE["basket_pending_avail_drop"] = 0.0
    if (not DRY_RUN) and has_any_pending_frz:
        cur_sold_tot, sold_tot_ok = _get_total_sell_amt_safe()

    last_av_b = _safe_float(_G_STATE.get("basket_roll_last_avail"), -1.0)
    dropped = max(0.0, last_av_b - avail) if (avail_ok and last_av_b >= 0.0 and avail < last_av_b - 1.0) else 0.0
    prev_other_frz = _safe_nonneg_float(_G_STATE.get("basket_last_other_ord_frz"), other_ord_frz)
    new_other_ord_delta = max(0.0, other_ord_frz - prev_other_frz) if frz_brk_ok else 0.0
    dropped_adj = max(0.0, dropped - new_other_ord_delta)
    other_fee_slack = max(10.0, new_other_ord_delta * 0.003) if new_other_ord_delta > 0.0 else 0.0
    avail_drop_rem = max(0.0, dropped_adj - other_fee_slack)
    carry_avail_drop = _safe_nonneg_float(_G_STATE.get("basket_pending_avail_drop"), 0.0) if has_any_pending_frz else 0.0
    if carry_avail_drop > 0.0 and avail_ok and last_av_b >= 0.0 and avail > last_av_b + 1.0:
        last_sd_b = _safe_float(_G_STATE.get("basket_roll_last_sold_tot"), -1.0)
        if sold_tot_ok and last_sd_b >= 0.0:
            sd_gain_b = max(0.0, cur_sold_tot - last_sd_b)
            unexp_rebound = max(0.0, (avail - last_av_b) - sd_gain_b)
        else:
            unexp_rebound = max(0.0, avail - last_av_b)
        if unexp_rebound > 0.0:
            carry_avail_drop = max(0.0, carry_avail_drop - unexp_rebound)
    last_fz_clr = _G_STATE.get("basket_last_frozen_q")
    fz_gain_init = (float(frozen_q) - float(last_fz_clr)) if ((last_fz_clr is not None) and (frozen_q is not None)) else 0.0
    fz_headroom_init = (float(frozen_q) - (known_nonpend_frz + other_ord_frz)) if ((frozen_q is not None) and frz_brk_ok) else 0.0
    fz_gain_rem = fz_gain_init
    fz_headroom_rem = fz_headroom_init
    pend_pfa_init = _sum_pending_freeze_amt(codes)

    prev_max_sh_before = 0.0
    raw_rem_before_clear = 0.0
    shrink_ratchet_hit = False
    pend_drop_explain = 0.0
    if (not DRY_RUN) and (frozen_q is not None):
        if (not has_any_pending_frz) and (not defer_nopend_reset):
            if frz_brk_ok:
                _commit_basket_frz_baseline(
                    frozen_q, known_nonpend_frz, other_ord_frz, known_pi_slack, other_pi_slack, cur_base_map, clear_catchup=True
                )
        elif frz_brk_ok:
            cur_base_tot = known_nonpend_frz + other_ord_frz
            ref_map = _G_STATE.get("basket_frz_ref_base_map")
            if isinstance(ref_map, dict) and (len(ref_map) > 0 or _safe_nonneg_float(_G_STATE.get("basket_frz_ref_base"), 0.0) <= 0.0):
                new_ord_base = 0.0
                for ok_m, amt_m in cur_base_map.items():
                    prev_m = _safe_nonneg_float(ref_map.get(ok_m), 0.0)
                    if amt_m > prev_m:
                        new_ord_base += (amt_m - prev_m)
            else:
                ref_base = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_base"), 0.0)
                new_ord_base = max(0.0, cur_base_tot - ref_base)
            obs_rate = _G_STATE.get("basket_observed_fee_rate")
            new_fee_slack = 0.0
            if new_ord_base > 0.0:
                if obs_rate is None:
                    new_fee_slack = max(10.0, new_ord_base * 0.003)
                elif obs_rate > 0.0:
                    new_fee_slack = max(5.0, new_ord_base * min(0.003, float(obs_rate)))

            cur_pi_tot = known_pi_slack + other_pi_slack
            ref_pi = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_pi"), 0.0)
            new_pi = max(0.0, cur_pi_tot - ref_pi)
            prev_new_pi = _safe_nonneg_float(_G_STATE.get("basket_last_new_pi"), 0.0)
            d_new_pi = max(0.0, new_pi - prev_new_pi)
            pi_excess = 0.0
            if new_pi > 1.0:
                last_fz = _G_STATE.get("basket_last_frozen_q")
                last_bs = _safe_nonneg_float(_G_STATE.get("basket_last_known_base"), cur_base_tot)
                holds_pi = _G_STATE.get("basket_broker_holds_pi")
                if holds_pi is True:
                    pi_excess = new_pi
                elif last_fz is not None:
                    dfz = float(frozen_q) - float(last_fz)
                    dbase = cur_base_tot - last_bs
                    net_delta = dfz - dbase
                    chk_pi = d_new_pi
                    if chk_pi > 10.0 and abs(net_delta - chk_pi) <= max(10.0, chk_pi * 0.1):
                        _G_STATE["basket_broker_holds_pi"] = True
                        _G_STATE["basket_pi_false_streak"] = 0
                        pi_excess = new_pi
                    elif holds_pi is None and abs(net_delta) <= 1.0:
                        pf_streak = int(_G_STATE.get("basket_pi_false_streak", 0)) + 1
                        _G_STATE["basket_pi_false_streak"] = pf_streak
                        if pf_streak >= 2:
                            _G_STATE["basket_broker_holds_pi"] = False
            _G_STATE["basket_last_new_pi"] = new_pi

            catchup_c6s = _G_STATE.get("basket_frz_catchup_c6s")
            if isinstance(catchup_c6s, set) and catchup_c6s:
                cu_map, cu_ok = _collect_live_buy_order_c6_map(catchup_c6s)
                ref_map_chk = ref_map if isinstance(ref_map, dict) else {}
                if cu_ok:
                    still_cu = set()
                    for ok_cu, c6_cu in cu_map.items():
                        if ok_cu in cur_base_map:
                            still_cu.add(c6_cu)
                            if ok_cu not in ref_map_chk:
                                catchup_lag_amt += cur_base_map[ok_cu]
                    _G_STATE["basket_frz_catchup_c6s"] = still_cu
                else:
                    for ok_cu, amt_cu in cur_base_map.items():
                        if ok_cu not in ref_map_chk:
                            catchup_lag_amt += amt_cu

            if catchup_lag_amt > 0.0 and new_ord_base > 0.0 and new_fee_slack > 0.0:
                catchup_lag_fee = new_fee_slack * min(1.0, catchup_lag_amt / new_ord_base)
            raw_rem_with_opaque = max(0.0, frozen_q - known_nonpend_frz - other_ord_frz - new_fee_slack - pi_excess)
            raw_rem_before_clear = raw_rem_with_opaque
            opaque_ext = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
            shrink_thresh = max(0.0, opaque_ext - catchup_lag_amt - catchup_lag_fee)
            sh_ticks_prev = int(_G_STATE.get("basket_opaque_shrink_ticks", 0))
            if sh_ticks_prev >= 1 and (last_fz_clr is not None) and pend_pfa_init > 0.0:
                pend_drop_explain = min(pend_pfa_init, avail_drop_rem + carry_avail_drop, max(0.0, fz_gain_init), max(0.0, fz_headroom_init))
            if (
                (raw_rem_with_opaque < shrink_thresh - 1.0)
                or (frozen_q < opaque_ext - 1.0)
                or (sh_ticks_prev >= 1 and pend_drop_explain > 0.0 and (raw_rem_with_opaque - pend_drop_explain) < shrink_thresh - 1.0)
            ):
                sh_ticks = sh_ticks_prev + 1
                sh_dt = _G_STATE.get("basket_opaque_shrink_dt")
                if sh_dt is None:
                    sh_dt = now_dt_frz
                    _G_STATE["basket_opaque_shrink_dt"] = sh_dt
                sh_elap = (now_dt_frz - sh_dt).total_seconds()
                if sh_elap < 0.0:
                    sh_dt = now_dt_frz
                    _G_STATE["basket_opaque_shrink_dt"] = sh_dt
                    sh_elap = 0.0
                prev_max_sh_before = 0.0 if sh_ticks == 1 else _safe_nonneg_float(_G_STATE.get("basket_opaque_shrink_max_rem"), 0.0)
                max_rem = raw_rem_with_opaque if sh_ticks == 1 else max(prev_max_sh_before, raw_rem_with_opaque)
                _G_STATE["basket_opaque_shrink_ticks"] = sh_ticks
                _G_STATE["basket_opaque_shrink_max_rem"] = max_rem
                if sh_ticks >= 2 and sh_elap >= 0.9:
                    shrink_ratchet_hit = True
                    opaque_ext = min(opaque_ext, max_rem)
                    _G_STATE["basket_opaque_ext_frozen"] = opaque_ext
                    _reset_basket_opaque_shrink_state()
            else:
                _reset_basket_opaque_shrink_state()

            rem_frz_q = max(0.0, raw_rem_with_opaque - opaque_ext)

    shrink_thresh_clr = max(0.0, opaque_pre_shrink - catchup_lag_amt - catchup_lag_fee)
    cur_opaque_after_sh = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
    opaque_shrank_or_shrinking = (
        (raw_rem_with_opaque is not None)
        and (opaque_pre_shrink > 0.0)
        and (
            (raw_rem_with_opaque < shrink_thresh_clr - 1.0)
            or (frozen_q is not None and frozen_q < opaque_pre_shrink - 1.0)
            or (cur_opaque_after_sh < opaque_pre_shrink - 1.0)
            or (pend_drop_explain > 0.0 and (raw_rem_with_opaque - pend_drop_explain) < shrink_thresh_clr - 1.0)
        )
    )
    consumed_implied = 0.0
    any_cleared_frz = False
    any_cleared_via_drop = False
    cleared_via_drop_c6s = set()
    cleared_avail_frz_amt = 0.0
    for code_d in codes:
        sld = _get_buy_slot(code_d, is_basket=True)
        if not sld.get("cash_freeze_pending"):
            continue
        pfa = _safe_nonneg_float(sld.get("pending_freeze_amt"), 0.0)
        cleared_frz = False
        cleared_via_drop = False
        if rem_frz_q is not None:
            leg_batch_fill = 0.0
            if rem_frz_q < pfa * 0.5:
                rst_p = _inspect_buy_restart_state(code_d, BUY_TAG)
                if rst_p["ok"]:
                    leg_batch_fill = max(0.0, rst_p["prior_amt"] + rst_p["live_partial_amt"] - _slot_batch_base_amt(sld))
            rem_unfilled_frz = max(0.0, pfa - leg_batch_fill)
            need_drop_amt = max(pfa, rem_unfilled_frz)
            if (rem_unfilled_frz <= max(10.0, pfa * 0.05)) or (rem_unfilled_frz > 0.0 and rem_frz_q >= rem_unfilled_frz * 0.5):
                has_rem_match = (rem_unfilled_frz > 0.0 and rem_frz_q >= rem_unfilled_frz * 0.5)
                used_rem_q = min(rem_frz_q, rem_unfilled_frz) if has_rem_match else 0.0
                rem_frz_q = max(0.0, rem_frz_q - rem_unfilled_frz)
                raw_rem_with_opaque = max(0.0, raw_rem_with_opaque - used_rem_q)
                if avail_drop_rem >= need_drop_amt:
                    avail_drop_rem = max(0.0, avail_drop_rem - need_drop_amt)
                elif has_rem_match:
                    left_d = need_drop_amt - avail_drop_rem
                    avail_drop_rem = 0.0
                    carry_avail_drop = max(0.0, carry_avail_drop - left_d)
                else:
                    avail_drop_rem = 0.0
                fz_gain_rem = max(0.0, fz_gain_rem - used_rem_q)
                fz_headroom_rem = max(0.0, fz_headroom_rem - used_rem_q)
                cleared_frz = True
            elif (
                opaque_shrank_or_shrinking
                and raw_rem_with_opaque >= max(10.0, rem_unfilled_frz * 0.5)
                and (
                    (avail_drop_rem >= pfa * 0.5 and avail_drop_rem > 0.0)
                    or (
                        carry_avail_drop > 0.0
                        and (avail_drop_rem + carry_avail_drop) >= pfa * 0.5
                        and (last_fz_clr is not None)
                        and (fz_gain_rem >= rem_unfilled_frz * 0.5 - 1.0)
                        and (fz_headroom_rem >= rem_unfilled_frz * 0.5 - 1.0)
                    )
                )
            ):
                if avail_drop_rem >= need_drop_amt:
                    avail_drop_rem = max(0.0, avail_drop_rem - need_drop_amt)
                else:
                    left_d = need_drop_amt - avail_drop_rem
                    avail_drop_rem = 0.0
                    carry_avail_drop = max(0.0, carry_avail_drop - left_d)
                raw_rem_with_opaque = max(0.0, raw_rem_with_opaque - rem_unfilled_frz)
                rem_frz_q = max(0.0, rem_frz_q - rem_unfilled_frz)
                fz_gain_rem = max(0.0, fz_gain_rem - rem_unfilled_frz)
                fz_headroom_rem = max(0.0, fz_headroom_rem - rem_unfilled_frz)
                cleared_avail_frz_amt += rem_unfilled_frz
                cleared_frz = True
                cleared_via_drop = True
        elif avail_ok and dropped_adj >= pfa * 0.5 and dropped_adj > 0.0:
            dropped_adj = max(0.0, dropped_adj - pfa)
            cleared_frz = True
            cleared_via_drop = True
        if (not cleared_frz) and avail_ok and sold_tot_ok:
            ref_av_f = _safe_nonneg_float(sld.get("freeze_ref_avail"), avail)
            ref_sd_f = _safe_nonneg_float(sld.get("freeze_ref_sold"), cur_sold_tot)
            sold_delta = max(0.0, cur_sold_tot - ref_sd_f)
            implied_frz = max(0.0, ((ref_av_f + sold_delta) - avail) - consumed_implied)
            if sold_delta > 1.0 and implied_frz >= pfa * 0.5:
                consumed_implied += pfa
                sld["cash_freeze_lag_ticks"] = int(sld.get("cash_freeze_lag_ticks", 0)) + 1
                start_dt = sld.get("cash_freeze_lag_start_dt")
                if start_dt is None:
                    sld["cash_freeze_lag_start_dt"] = now_dt_frz
                    start_dt = now_dt_frz
                elapsed_frz_s = (now_dt_frz - start_dt).total_seconds()
                if elapsed_frz_s < 0.0:
                    sld["cash_freeze_lag_start_dt"] = now_dt_frz
                    elapsed_frz_s = 0.0
                if sld["cash_freeze_lag_ticks"] >= 2 and elapsed_frz_s >= 0.9:
                    cleared_frz = True
                    cleared_via_drop = True
            else:
                sld["cash_freeze_lag_ticks"] = 0
                sld["cash_freeze_lag_start_dt"] = None
        if cleared_frz:
            _reset_buy_cash_freeze_state(sld)
            any_cleared_frz = True
            if cleared_via_drop:
                any_cleared_via_drop = True
                c6_dv = _code6(code_d)
                if c6_dv:
                    cleared_via_drop_c6s.add(c6_dv)

    if not DRY_RUN:
        rem_pend_pfa = _sum_pending_freeze_amt(codes)
        _G_STATE["basket_pending_avail_drop"] = min(rem_pend_pfa, avail_drop_rem + carry_avail_drop) if rem_pend_pfa > 0.0 else 0.0

    if cleared_avail_frz_amt > 0.0:
        prev_max_sh = _safe_nonneg_float(_G_STATE.get("basket_opaque_shrink_max_rem"), 0.0)
        _G_STATE["basket_opaque_shrink_max_rem"] = max(0.0, prev_max_sh - cleared_avail_frz_amt)
        cur_opq_now = _safe_nonneg_float(_G_STATE.get("basket_opaque_ext_frozen"), 0.0)
        if shrink_ratchet_hit or (cur_opq_now < opaque_pre_shrink - 1.0):
            if (
                (last_fz_clr is not None)
                and (frozen_q is not None)
                and (fz_gain_init >= cleared_avail_frz_amt * 0.5 - 1.0)
                and (fz_headroom_init >= cleared_avail_frz_amt * 0.5 - 1.0)
            ):
                if shrink_ratchet_hit:
                    adj_max_rem = max(prev_max_sh_before, max(0.0, raw_rem_before_clear - cleared_avail_frz_amt))
                    _G_STATE["basket_opaque_ext_frozen"] = min(opaque_pre_shrink, adj_max_rem)
                else:
                    _G_STATE["basket_opaque_ext_frozen"] = max(0.0, cur_opq_now - cleared_avail_frz_amt)

    if (not DRY_RUN) and any_cleared_frz and (frozen_q is not None):
        ok_sync_start = _sync_basket_frz_baseline_after_clear(
            codes, frozen_q, cur_base_map, known_pi_slack,
            require_frz_catchup=any_cleared_via_drop,
        )
        if (not ok_sync_start) and cleared_via_drop_c6s:
            cu_s = _G_STATE.get("basket_frz_catchup_c6s")
            if not isinstance(cu_s, set):
                cu_s = set()
                _G_STATE["basket_frz_catchup_c6s"] = cu_s
            cu_s.update(cleared_via_drop_c6s)

    sell_c6s = _get_sell_c6_set()
    n_legs = float(len(codes))
    any_inflight = False
    cum_filled_sum = 0.0
    leg_cur_inf = {}
    for code in codes:
        sl = _get_buy_slot(code, is_basket=True)
        if not (sl["sent"] or sl["chase_pending"]):
            _reset_buy_cash_freeze_state(sl)
        if (not DRY_RUN) and (not _is_buy_slot_busy(sl)):
            tot_new, _, pos_ok = _get_pos_volumes_safe(code)
            has_live_b, ord_ok1 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_UNKNOWN_STATUSES)
            has_any_b, ord_ok2 = _has_order_with_statuses_safe(code, BUY_TAG, _ACTIVE_OR_FILLED_STATUSES)
            if (not pos_ok) or (not ord_ok1) or (not ord_ok2):
                return
            if has_live_b:
                rst = _inspect_buy_restart_state(code, BUY_TAG)
                if not rst["ok"]:
                    _log("WARN 查询柜台滚动在途买单失败, 暂缓接管等待下秒重试: {0}".format(code))
                    return
                sl["sent"] = True
                sl["sent_ts"] = _trading_now_sec()
                sl["swap_in_progress"] = True
                _apply_live_buy_rst_meta(sl, rst)
                p_sh = rst["prior_sh"]
                p_amt = rst["prior_amt"]
                if p_sh > 0 and tot_new > (p_sh + rst["live_partial_sh"]):
                    p_sh = max(p_sh, tot_new - rst["live_partial_sh"])
                if p_sh > 0 or p_amt > 0.0:
                    _apply_swap_prior_to_slot(sl, p_sh, p_amt, rst["prior_batch_cnt"])
                if sl["committed_cash"] <= 0.0:
                    sl["committed_cash"] = p_amt + rst["live_partial_amt"] + rst["live_rem_commit"]
                    sl["committed_cash_gross"] = p_amt + rst["live_partial_amt"] + rst["live_rem_gross"]
                _apply_basket_live_chase_from_rst(sl, rst, p_sh)
                _restore_pre_bury_slot_on_adopt(sl, code, rst, tk=_get_tick_dict(ticks, code), is_basket=True)
            elif (not sl["chase_mode"]) and (not sl["swap_in_progress"]) and has_any_b:
                rst = _inspect_buy_restart_state(code, BUY_TAG)
                if not rst["ok"]:
                    _log("WARN 查询柜台滚动已成买单失败, 暂缓下单防重单: {0}".format(code))
                    return
                if rst["prior_amt"] > 0.0:
                    for k in rst["term_keys"]:
                        sl["handled_oids"][k] = True
                    cum_r = max(rst["prior_sh"], tot_new)
                    _apply_swap_prior_to_slot(sl, cum_r, rst["prior_amt"], rst["prior_batch_cnt"])
                    sl["committed_cash"] = rst["prior_amt"]
                    sl["committed_cash_gross"] = rst["prior_amt"]
                    sl["swap_in_progress"] = True
                    if rst["has_chase_tag"]:
                        sl["chase_used"] = True
        is_leg_inflight = (sl["sent"] or sl["chase_pending"]) and (not sl["done"]) and (not sl["canceled"])
        sl_filled_base = _slot_cum_filled_amt(sl)
        cur_inf_i = max(0.0, _safe_nonneg_float(sl.get("committed_cash"), 0.0) - _slot_batch_base_amt(sl)) if is_leg_inflight else 0.0
        if is_leg_inflight:
            any_inflight = True
            if (not DRY_RUN) and sl.get("chase_pending"):
                rst_cp = _inspect_buy_restart_state(code, BUY_TAG)
                if rst_cp["ok"] and rst_cp.get("stock_orders", 0) > 0:
                    sl_filled_base = max(sl_filled_base, rst_cp["prior_amt"] + rst_cp["live_partial_amt"])
                    cur_inf_i = rst_cp["live_rem_commit"]
        cum_filled_sum += sl_filled_base
        leg_cur_inf[code] = cur_inf_i

    infl_c = 0.0
    unfrozen_infl = 0.0
    any_thaw_or_err = any_inflight
    for code in codes:
        sl_i = _get_buy_slot(code, is_basket=True)
        if (sl_i["sent"] or sl_i["chase_pending"]) and (not sl_i["done"]) and (not sl_i["canceled"]):
            cur_inf = leg_cur_inf.get(code, 0.0)
            infl_c += cur_inf
            if sl_i.get("cash_freeze_pending"):
                unfrozen_infl += cur_inf
        if (not sl_i["done"]) and (not sl_i["canceled"]) and (_safe_pos_float(sl_i.get("retry_thaw_need"), 0.0) > 0.0 or sl_i.get("order_error_pending")):
            any_thaw_or_err = True
    frozen_infl = max(0.0, infl_c - unfrozen_infl)
    _G_STATE["basket_wave_ref_avail"] = avail + frozen_infl

    dry_spent_sum = sum(_safe_nonneg_float(_get_buy_slot(c, is_basket=True).get("dry_swap_spent"), 0.0) for c in codes)
    total_pool = avail if DRY_RUN else (avail + cum_filled_sum + frozen_infl)
    allowed_tot = total_pool * BUY_CASH_RATIO
    if BUY_MAX_CASH > 0.0:
        allowed_tot = min(allowed_tot, BUY_MAX_CASH)
    target_per_leg = allowed_tot / n_legs
    ratio_adj = BUY_CASH_RATIO if BUY_CASH_RATIO >= 0.95 else 0.995
    slice_gate = (BUY_SWAP_MIN_SLICE_CASH if rolling_active else min(BUY_SWAP_MIN_SLICE_CASH, 5000.0)) * ratio_adj
    if BUY_MAX_CASH > 0.0:
        slice_gate = min(slice_gate, (BUY_MAX_CASH / n_legs) * 0.95)
    now_tbr = _trading_now_sec()
    late_cleared_c6 = set()

    for code in codes:
        sl = _get_buy_slot(code, is_basket=True)
        if _is_buy_slot_busy(sl):
            continue
        if rolling_active and (_code6(code) in sell_c6s):
            continue
        if int(sl.get("swap_batch_cnt", 0)) >= 8:
            sl["done"] = True
            continue
        leg_spent = _safe_nonneg_float(sl.get("dry_swap_spent"), 0.0) if DRY_RUN else _slot_cum_filled_amt(sl)
        leg_rem = max(0.0, target_per_leg - leg_spent)
        if (not DRY_RUN) and _safe_pos_float(sl.get("retry_thaw_need"), 0.0) > 0.0:
            exp_leg_thaw = min(max(leg_rem, slice_gate), sl["retry_thaw_need"])
            if BUY_MAX_CASH > 0.0:
                exp_leg_thaw = min(exp_leg_thaw, BUY_MAX_CASH / n_legs)
            if _wait_buy_retry_thaw(sl, _get_avail_cash(), exp_leg_thaw * 0.95, now_tbr):
                continue
        cur_avail = _get_avail_cash()
        eff_cur = max(0.0, cur_avail - dry_spent_sum) if DRY_RUN else cur_avail
        other_c = 0.0
        for oc in codes:
            if oc != code:
                osl = _get_buy_slot(oc, is_basket=True)
                if (osl["sent"] or osl["chase_pending"]) and (not osl["done"]) and (not osl["canceled"]):
                    other_c += leg_cur_inf.get(oc, 0.0)
        async_avail = max(0.0, _G_STATE["basket_wave_ref_avail"] - other_c)
        eff_cash = min(leg_rem, eff_cur, async_avail)

        if rolling_active and int(sl.get("swap_batch_cnt", 0)) == 0:
            init_bought_ref = _safe_nonneg_float(_G_STATE.get("init_prior_bought_amt"), 0.0) + _safe_nonneg_float(_G_STATE.get("init_live_buy_commit"), 0.0)
            wave_pool = _G_STATE["basket_wave_ref_avail"] if DRY_RUN else (_G_STATE["basket_wave_ref_avail"] + cum_filled_sum)
            wave_recycled = (wave_pool - (_G_STATE["init_avail_cash"] + init_bought_ref)) + _safe_nonneg_float(_G_STATE.get("init_prior_sold_amt"), 0.0)
            if wave_recycled < BUY_SWAP_MIN_SLICE_CASH - 1e-6:
                continue
        if eff_cash < slice_gate - 1e-6:
            if fully_cleared and (sl.get("swap_in_progress") or sl.get("chase_mode")) and (not any_thaw_or_err):
                sl["done"] = True
            continue

        open_ref, zt_px = _resolve_basket_buy_ref(code)
        tk = _get_tick_dict(ticks, code)
        if not isinstance(tk, dict):
            continue
        sl["swap_in_progress"] = True
        pre_av_send = cur_avail
        if (not DRY_RUN) and _G_STATE["basket_wave_ref_avail"] > 0.0:
            inter_drop = max(0.0, (_G_STATE["basket_wave_ref_avail"] - frozen_infl) - pre_av_send)
            if inter_drop > 1.0:
                inter_cleared_c6 = set()
                frozen_infl = _drain_pending_freeze_via_drop(codes, code, inter_drop, frozen_infl, inter_cleared_c6, require_post_thresh=False)
                _G_STATE["basket_wave_ref_avail"] = pre_av_send + frozen_infl
                if inter_cleared_c6:
                    any_pend_inter = _has_any_pending_freeze(codes)
                    _av_i, _frz_i, _ok_fi = _get_avail_and_frozen_safe()
                    if _ok_fi and (_frz_i is not None):
                        ok_sync_i = _sync_basket_frz_baseline_after_clear(
                            codes, _frz_i, cur_base_map, known_pi_slack,
                            only_c6_set=(None if not any_pend_inter else inter_cleared_c6),
                            require_frz_catchup=True,
                        )
                        if ok_sync_i:
                            if not any_pend_inter:
                                cur_base_map = dict(_G_STATE.get("basket_frz_ref_base_map") or {})
                                known_pi_slack = _safe_nonneg_float(_G_STATE.get("basket_frz_ref_pi"), 0.0)
                            else:
                                for _ok_k, _ok_v in (_G_STATE.get("basket_frz_ref_base_map") or {}).items():
                                    if _ok_k not in cur_base_map:
                                        cur_base_map[_ok_k] = _ok_v
                        else:
                            late_cleared_c6.update(inter_cleared_c6)
                    else:
                        late_cleared_c6.update(inter_cleared_c6)

        ok_b = _execute_open_direct_for_slot(
            ContextInfo, sl, code, open_ref, zt_px, BUY_BASKET_MAX_CHASE_PCT,
            eff_cash, 1.0, leg_rem, 0, hhmmss, tk, "边卖边买篮子#{0}".format(int(sl.get("swap_batch_cnt", 0)) + 1),
            strict_no_pullback=True
        )
        if ok_b:
            sl["pre_bury_shares"] = 0
            sl["pre_bury_budget"] = 0.0
            if not DRY_RUN:
                any_thaw_or_err = True
                post_av_send = _get_avail_cash()
                base_in_slot = _slot_batch_base_amt(sl)
                ord_com = max(0.0, _safe_nonneg_float(sl.get("committed_cash"), 0.0) - base_in_slot)
                ord_gross_s = max(0.0, _safe_nonneg_float(sl.get("committed_cash_gross"), 0.0) - base_in_slot)
                leg_cur_inf[code] = ord_com
                send_drop = pre_av_send - post_av_send
                if send_drop < ord_com * 0.5:
                    sl["cash_freeze_pending"] = True
                    sl["pending_freeze_amt"] = ord_com
                    sl["freeze_ref_avail"] = post_av_send
                    sd_now, sd_ok_now = _get_total_sell_amt_safe()
                    sl["freeze_ref_sold"] = sd_now if sd_ok_now else 0.0
                    sl["cash_freeze_lag_ticks"] = 0
                    sl["cash_freeze_lag_start_dt"] = None
                    _G_STATE["basket_wave_ref_avail"] = max(0.0, _G_STATE["basket_wave_ref_avail"])
                else:
                    _reset_buy_cash_freeze_state(sl)
                    frozen_infl += ord_com
                    extra_drop = max(0.0, send_drop - ord_com)
                    other_pend_pfas = [
                        _safe_nonneg_float(_get_buy_slot(oc_p, is_basket=True).get("pending_freeze_amt"), 0.0)
                        for oc_p in codes
                        if (oc_p != code) and _get_buy_slot(oc_p, is_basket=True).get("cash_freeze_pending")
                    ]
                    if ord_gross_s > 0.0 and send_drop >= ord_gross_s - 1.0:
                        fee_d = max(0.0, send_drop - ord_gross_s)
                        if (not other_pend_pfas) or (min(other_pend_pfas) > 2.0 and fee_d < min(other_pend_pfas) * 0.5 - 1.0):
                            if fee_d <= 1.0:
                                _G_STATE["basket_observed_fee_rate"] = 0.0
                            elif fee_d <= max(15.0, ord_gross_s * 0.005):
                                _G_STATE["basket_observed_fee_rate"] = min(0.003, fee_d / ord_gross_s) if ord_gross_s >= 5000.0 else 0.003
                    if extra_drop > 1.0:
                        frozen_infl = _drain_pending_freeze_via_drop(codes, code, extra_drop, frozen_infl, late_cleared_c6, require_post_thresh=True)
                    _G_STATE["basket_wave_ref_avail"] = post_av_send + frozen_infl
            if fully_cleared:
                sl["swap_final_sent"] = True
            if DRY_RUN:
                add_dry = _safe_nonneg_float(sl.get("committed_cash"), 0.0)
                dry_spent_sum += add_dry
                _finalize_dry_swap_batch(sl, fully_cleared, add_dry)
        elif fully_cleared and sl.get("swap_in_progress") and (not any_thaw_or_err):
            lim_chk_b = _calc_cage_buy_px(tk, zt_px)
            sh_chk_b, _ = _calc_buy_shares(code, eff_cash, lim_chk_b, 1.0, leg_rem, 0)
            if sh_chk_b <= 0:
                sl["done"] = True

    if not DRY_RUN:
        _sync_rolling_basket_eod(codes, late_cleared_c6, cur_base_map, known_pi_slack)


def _sync_rolling_basket_eod(codes, late_cleared_c6, cur_base_map, known_pi_slack):
    av_end, frz_end, ok_end = _get_avail_and_frozen_safe()
    _G_STATE["basket_roll_last_avail"] = av_end if ok_end else -1.0
    if ok_end and (_safe_nonneg_float(_G_STATE.get("basket_pending_avail_drop"), 0.0) > 0.0):
        sd_end, sd_ok_end = _get_total_sell_amt_safe()
        _G_STATE["basket_roll_last_sold_tot"] = sd_end if sd_ok_end else -1.0
    else:
        _G_STATE["basket_roll_last_sold_tot"] = -1.0
    cu_set_end = _G_STATE.get("basket_frz_catchup_c6s")
    if not isinstance(cu_set_end, set):
        cu_set_end = set()
        _G_STATE["basket_frz_catchup_c6s"] = cu_set_end
    sync_c6s_end = set(late_cleared_c6) | cu_set_end
    if sync_c6s_end and ok_end and (frz_end is not None):
        any_pend_end = _has_any_pending_freeze(codes)
        prev_map_end = cur_base_map
        cu_map_ready = True
        if cu_set_end and any_pend_end:
            cu_key_map, cu_ok_end = _collect_live_buy_order_c6_map(cu_set_end)
            if cu_ok_end:
                prev_map_end = {k_m: v_m for k_m, v_m in cur_base_map.items() if k_m not in cu_key_map}
            else:
                cu_map_ready = False
        ok_sync_end = cu_map_ready and _sync_basket_frz_baseline_after_clear(
            codes, frz_end, prev_map_end, known_pi_slack,
            only_c6_set=(None if not any_pend_end else sync_c6s_end),
            require_frz_catchup=True,
        )
        if ok_sync_end:
            _G_STATE["basket_frz_catchup_c6s"] = set()
        else:
            _G_STATE["basket_frz_catchup_c6s"] = sync_c6s_end
    elif late_cleared_c6:
        cu_set_end.update(late_cleared_c6)
    kn_e, ot_e, kpi_e, opi_e, ok_e = _calc_basket_frozen_breakdown_detail(codes)
    _G_STATE["basket_last_frozen_q"] = frz_end if (ok_end and ok_e) else None
    if ok_e:
        _G_STATE["basket_last_other_ord_frz"] = ot_e
        _G_STATE["basket_last_known_base"] = kn_e + ot_e
        if any(_get_buy_slot(c_f, is_basket=True).get("cash_freeze_pending") for c_f in codes):
            _G_STATE["basket_last_new_pi"] = max(0.0, (kpi_e + opi_e) - _safe_nonneg_float(_G_STATE.get("basket_frz_ref_pi"), 0.0))


def _check_buy(ContextInfo, hhmmss):
    if BUY_MODE == "NONE":
        return
    cancel_hhmm = _resolve_buy_cancel_hhmm()
    if BUY_MODE == "BASKET":
        _check_buy_basket(ContextInfo, hhmmss, cancel_hhmm)
    elif BUY_CODE:
        _check_buy_single(ContextInfo, hhmmss, cancel_hhmm)

# --- [06_callbacks_and_main.py] ---
def _is_cb_session_ready(st, info):
    if DRY_RUN or st.get("config_blocked") or (not st.get("initialized")):
        return False
    if _today_str() != TRADE_DATE:
        return False
    hhmmss = _hhmmss_int()
    if hhmmss < 92530 or hhmmss >= 150000 or (113000 <= hhmmss < 130000):
        return False
    raw_aid = _extract_info_field(info, ("m_strAccountID", "accountID", "account_id"))
    if raw_aid is not None and str(raw_aid).strip():
        if str(raw_aid).strip() != str(ACCOUNT_ID or "").strip():
            return False
    return True


def orderError_callback(ContextInfo, passorderInfo, msg=""):
    """
    R5-P1-2+R6: 接管大 QMT 柜台本地/网关同步预检废单(不进 ORDER 列表):
      - 异常安全访问 passorderInfo (兼容对象/dict/str/None 与 SH600000/SZ000001 格式)
      - 同步回调标记 inflight_order['errored']=True 阻止误置 sent=True
      - 异步回调仅匹配真正在途未终结槽位并在 2 秒退避上限内受控恢复
    """
    global _G_STATE
    try:
        st = _get_ctx_state(ContextInfo)
        _G_STATE = st
        if DRY_RUN:
            return
        raw_aid = _extract_info_field(passorderInfo, ("accountID", "accountId", "m_strAccountID", "account_id"))
        if raw_aid is not None and str(raw_aid).strip():
            if str(raw_aid).strip() != str(ACCOUNT_ID or "").strip():
                return

        raw_code = _extract_info_field(passorderInfo, ("orderCode", "stockCode", "code", "m_strInstrumentID"))
        raw_op = _extract_info_field(passorderInfo, ("opType", "op_type", "m_nOpType"))
        raw_tag = _extract_info_field(passorderInfo, ("userOrderId", "strategyName", "m_strRemark", "m_strOrderRemark", "tag"))
        try:
            msg_str = str(msg or "")
        except Exception:
            msg_str = ""
        try:
            info_str = passorderInfo if isinstance(passorderInfo, str) else ""
        except Exception:
            info_str = ""
        search_txt = msg_str + " " + info_str

        c6 = _norm_err_code6(raw_code)
        tag_str = str(raw_tag or "")
        op_int = _safe_int(raw_op, -1)

        if not tag_str:
            for tg in (TP_TAG, BUY_TAG, SELL_TAG):
                if tg in search_txt:
                    tag_str = tg
                    break
        if not c6:
            all_cfg_codes = [BUY_CODE] + list(BUY_BASKET or []) + _get_all_sell_codes()
            for cc in all_cfg_codes:
                cc6 = _code6(cc)
                if cc6 and (cc in search_txt or cc6 in search_txt):
                    c6 = cc6
                    break

        infl = st.get("inflight_order")
        is_sync = False
        if isinstance(infl, dict):
            if (not c6) or (c6 == infl.get("code6")):
                is_sync = True
                if not c6:
                    c6 = str(infl.get("code6") or "")
                if not tag_str:
                    tag_str = str(infl.get("tag") or "")
                if op_int not in (23, 24):
                    op_int = 23 if infl.get("is_buy") else 24

        _log("[ORDER_ERROR_CALLBACK] code={0} op={1} tag={2} sync={3} msg={4}".format(
            c6 or "UNKNOWN", op_int, tag_str or "NONE", is_sync, msg_str))

        if is_sync:
            infl["errored"] = True
            return

        now_tsec = _trading_now_sec()
        is_buy = (op_int == 23) or (BUY_TAG in tag_str)
        is_tp = (TP_TAG in tag_str)
        is_sell = (op_int == 24) or (SELL_TAG in tag_str) or is_tp

        buy_match_by_code = (not is_sell) and c6 and (c6 == _code6(BUY_CODE) or any(_code6(x) == c6 for x in (BUY_BASKET or [])))
        sell_match_by_code = (not is_buy) and c6 and any(_code6(x) == c6 for x in _get_all_sell_codes())

        if is_buy or buy_match_by_code or ((not is_sell) and (not c6)):
            matched_buy = []
            if BUY_MODE == "BASKET":
                seen_eb = {}
                for bc in (BUY_BASKET or []):
                    if bc and (bc not in seen_eb) and ((not c6) or _code6(bc) == c6):
                        seen_eb[bc] = True
                        bs = _get_buy_slot(bc, is_basket=True)
                        if bs.get("sent") and (not bs.get("done")) and (not bs.get("canceled")):
                            matched_buy.append((bc, bs))
            elif BUY_CODE and ((not c6) or _code6(BUY_CODE) == c6):
                bs = _get_buy_slot(BUY_CODE, is_basket=False)
                if bs.get("sent") and (not bs.get("done")) and (not bs.get("canceled")):
                    matched_buy.append((BUY_CODE, bs))
            for bc, bs in matched_buy:
                bs["order_error_pending"] = True
                bs["order_error_ts"] = now_tsec
                _record_buy_send_err(bs, bc)
            if is_buy or (buy_match_by_code and len(matched_buy) > 0):
                return

        if is_sell or sell_match_by_code or ((not is_buy) and (not c6)):
            matched_sell = []
            if SELL_CODE and ((not c6) or _code6(SELL_CODE) == c6):
                matched_sell.append((SELL_CODE, _get_sell_slot(SELL_CODE, is_basket=False)))
            seen_es = {}
            for sc in (SELL_BASKET or []):
                if sc and sc != SELL_CODE and (sc not in seen_es) and ((not c6) or _code6(sc) == c6):
                    seen_es[sc] = True
                    matched_sell.append((sc, _get_sell_slot(sc, is_basket=True)))
            for _sc, ss in matched_sell:
                if (
                    (is_tp and ss.get("pre_tp_sent") and (not ss.get("pre_tp_canceled")))
                    or ((not tag_str) and is_sell and ss.get("pre_tp_sent") and (not ss.get("sell_active")) and (not ss.get("pre_tp_canceled")))
                ):
                    ss["pre_tp_error_pending"] = True
                    ss["pre_tp_error_ts"] = now_tsec
                    ss["pre_tp_send_err_cnt"] = int(ss.get("pre_tp_send_err_cnt", 0)) + 1
                    ss["pre_tp_last_err_ts"] = now_tsec
                elif ((SELL_TAG in tag_str) or (not tag_str)) and ss.get("sell_active") and (not ss.get("sell_done")):
                    ss["sell_error_pending"] = True
                    ss["sell_error_ts"] = now_tsec
                    ss["sell_last_ts"] = now_tsec
                    ss["sell_send_err_cnt"] = int(ss.get("sell_send_err_cnt", 0)) + 1
                    ss["sell_last_send_failed"] = True
    except Exception as e:
        _log("ERR orderError_callback: {0}".format(e))


def _dispatch_tick_safe(ContextInfo, trigger_source="on_timer"):
    """统一调度入口: st['in_dispatch'] 重入锁严格单线程执行, 且对被撞锁毫秒回调标记 pending_fast_dispatch 退出前补跑"""
    global _G_STATE
    st = _get_ctx_state(ContextInfo)
    _G_STATE = st

    if not st.get("initialized"):
        return False
    if st.get("in_dispatch"):
        if trigger_source != "on_timer":
            st["pending_fast_dispatch"] = trigger_source
        return False

    st["in_dispatch"] = True
    cur_src = trigger_source
    last_ret = False
    try:
        if AUTO_JSON_ENABLED and (not st.get("auto_json_resolved")):
            _try_load_auto_json(ContextInfo, st, from_init=False)
        if st.get("config_blocked"):
            return False
        if (AUTO_JSON_ENABLED and st.get("auto_json_resolved")
                and (not AUTO_JSON_MANUAL_OVERRIDE) and (not st.get("auto_json_manual_buy"))
                and (not st.get("auto_json_tail_loaded"))):
            _try_load_auto_json_tail(ContextInfo, st)
        if st.get("config_blocked"):
            return False
        for _pass in range(3):
            st["pending_fast_dispatch"] = ""
            if (AUTO_JSON_ENABLED and (not st.get("auto_json_resolved"))
                    and (not AUTO_JSON_MANUAL_OVERRIDE)
                    and (not st.get("auto_json_manual_buy")) and (not st.get("auto_json_manual_sell"))
                    and BUY_MODE == "NONE" and (not SELL_CODE) and (not SELL_BASKET)):
                last_ret = False
                break
            if _today_str() != TRADE_DATE:
                if not st["date_warned"]:
                    st["date_warned"] = True
                    _log("DATE LOCK 拒单保护: 配置日期={0} != 今天={1}, 自动静默停止!".format(
                        TRADE_DATE, _today_str()))
                last_ret = False
                break
            hhmmss = _hhmmss_int()
            if cur_src != "on_timer":
                if hhmmss < 92530 or hhmmss >= 150000 or (113000 <= hhmmss < 130000):
                    last_ret = False
                    break
            else:
                if hhmmss < 92530 or hhmmss >= 150000 or (113005 < hhmmss < 130000):
                    if DRY_RUN and (not st.get("idle_window_logged")) and (hhmmss < 92530 or hhmmss >= 150000):
                        st["idle_window_logged"] = True
                        _log("[DRY_RUN待机] 当前非交易时段({0}), 参数正常, 将在09:25:30自动激活".format(_now_str()))
                    last_ret = False
                    break

            cancel_hhmm = _resolve_buy_cancel_hhmm()
            if BUY_MODE in ("OPEN_DIRECT", "BREAKOUT", "TAIL_DIRECT") and BUY_CODE:
                bslot = _get_buy_slot(BUY_CODE, is_basket=False)
                if (bslot["sent"] or bslot["chase_pending"]) and (not bslot["canceled"]) and (not bslot["done"]) and hhmmss >= cancel_hhmm * 100:
                    _try_cancel_timeout_buy(ContextInfo, bslot, BUY_CODE, cancel_hhmm, hhmmss, "买入")
            elif BUY_MODE == "BASKET" and BUY_BASKET:
                seen_bt = {}
                for code in BUY_BASKET:
                    if (not code) or (code in seen_bt):
                        continue
                    seen_bt[code] = True
                    bslot = _get_buy_slot(code, is_basket=True)
                    if (bslot["sent"] or bslot["chase_pending"]) and (not bslot["canceled"]) and (not bslot["done"]) and hhmmss >= cancel_hhmm * 100:
                        _try_cancel_timeout_buy(ContextInfo, bslot, code, cancel_hhmm, hhmmss, "反攻篮子")

            if 113000 <= hhmmss <= 113005:
                _update_5m_bar_at_1130(ContextInfo, hhmmss)
                last_ret = False
                break

            if 145400 <= hhmmss <= 145730:
                _maybe_trigger_native_tail_d4b(ContextInfo, st)
            _check_sell_single(ContextInfo, hhmmss)
            _check_sell_basket(ContextInfo, hhmmss)
            pre_buy_av, pre_buy_ok = _get_avail_cash_safe()
            _check_buy(ContextInfo, hhmmss)
            cur_av, av_ok = _get_avail_cash_safe()
            if av_ok and ((not pre_buy_ok) or cur_av <= pre_buy_av + 1.0):
                st["last_avail_cash"] = cur_av
            last_ret = True

            nxt_src = st.get("pending_fast_dispatch")
            if not nxt_src:
                break
            cur_src = nxt_src
        return last_ret
    except Exception as e:
        _log("ERR {0} 异常已捕获(策略未崩溃): {1}".format(cur_src, e))
        return False
    finally:
        st["pending_fast_dispatch"] = ""
        st["in_dispatch"] = False


def on_timer(ContextInfo):
    _dispatch_tick_safe(ContextInfo, "on_timer")


def deal_callback(ContextInfo, dealInfo):
    """v2.4 原生毫秒级成交回调: 卖出成交到达立刻触发换仓买入检查, 防重入锁保驾护航"""
    global _G_STATE
    try:
        st = _get_ctx_state(ContextInfo)
        _G_STATE = st
        if not _is_cb_session_ready(st, dealInfo):
            return
        raw_dt = _extract_info_field(dealInfo, ("m_strTradeDate", "tradeDate", "m_strDate"))
        cb_dt = _norm_cb_date_str(raw_dt)
        if cb_dt and cb_dt != TRADE_DATE:
            return
        raw_code = _extract_info_field(dealInfo, ("m_strInstrumentID", "stockCode", "code"))
        vol = _safe_int(_extract_info_field(dealInfo, ("m_nVolume", "volume")), 0)
        amt = _safe_nonneg_float(_extract_info_field(dealInfo, ("m_dTradeAmount", "tradeAmount", "amount")), 0.0)
        oid = str(_extract_info_field(dealInfo, ("m_strOrderSysID", "orderSysID", "orderId")) or "")
        d_px = _safe_nonneg_float(_extract_info_field(dealInfo, ("m_dPrice", "price", "m_dTradedPrice")), 0.0)
        if d_px <= 0.0 and vol > 0 and amt > 0.0:
            d_px = amt / float(vol)
        is_sell_d = _is_sell_deal_info(dealInfo)
        if d_px > 0.0 and raw_code:
            c6_d = _code6(str(raw_code))
            if is_sell_d:
                for sc_d in _get_all_sell_codes():
                    if _code6(sc_d) == c6_d:
                        sl_d = _get_sell_slot(sc_d, is_basket=(sc_d != SELL_CODE))
                        if _safe_pos_float(sl_d.get("sell_trigger_ref_px"), 0.0) > 0.0:
                            _check_and_log_fill_slippage(False, sc_d, d_px, sl_d["sell_trigger_ref_px"], "成交回调vs触发参考价")
                        break
            else:
                if BUY_CODE and _code6(BUY_CODE) == c6_d:
                    bs_d = _get_buy_slot(BUY_CODE, is_basket=False)
                    ref_bd = BUY_TRIGGER_PX if (BUY_MODE == "BREAKOUT" and BUY_TRIGGER_PX > 0.0) else (_safe_pos_float(bs_d.get("open_ref_px"), 0.0) or BUY_OPEN_REF_PX)
                    if ref_bd > 0.0:
                        _check_and_log_fill_slippage(True, BUY_CODE, d_px, ref_bd, "成交回调vs参考价")
                elif BUY_MODE == "BASKET":
                    for bc_d in (BUY_BASKET or []):
                        if bc_d and _code6(bc_d) == c6_d:
                            op_bd, _zt_bd = _resolve_basket_buy_ref(bc_d)
                            if op_bd > 0.0:
                                _check_and_log_fill_slippage(True, bc_d, d_px, op_bd, "成交回调vs开盘价")
                            break
        if not _has_pending_buy_task():
            return
        if not is_sell_d:
            return
        _log("[SWAP_MS] 成交回调到达@{0} {1} vol={2} amt={3:.2f}".format(
            _now_ms_str(), str(raw_code or "SELL"), vol, amt))
        _append_swap_ms_log({
            "event": "deal_callback",
            "code": str(raw_code or "SELL"),
            "order_id": oid,
            "traded_vol": vol,
            "traded_px": d_px,
            "available": _safe_nonneg_float(st.get("last_avail_cash"), 0.0),
            "delta_ms": _swap_delta_ms(st),
            "dry_run": DRY_RUN,
        })
        _dispatch_tick_safe(ContextInfo, "deal_callback")
    except Exception as e:
        _log("ERR deal_callback: {0}".format(e))


def account_callback(ContextInfo, accountInfo):
    """v2.4 原生毫秒级资金回调: 可用资金增加且存在待买入任务时毫秒级触发换仓买入"""
    global _G_STATE
    try:
        st = _get_ctx_state(ContextInfo)
        _G_STATE = st
        if not _is_cb_session_ready(st, accountInfo):
            return
        avail_info = _extract_info_field(accountInfo, ("m_dAvailable", "available", "m_dEnableBalance"))
        new_avail = _safe_nonneg_float(avail_info, None)
        if new_avail is None:
            av_q, av_ok = _get_avail_cash_safe()
            if not av_ok:
                return
            new_avail = av_q
        prev_avail = _safe_nonneg_float(st.get("last_avail_cash"), st.get("init_avail_cash", 0.0))
        if new_avail <= prev_avail + 1.0:
            st["last_avail_cash"] = new_avail
            return
        st["last_avail_cash"] = new_avail
        if not _has_pending_buy_task():
            return
        _log("[SWAP_MS] 资金变化到达@{0} 可用={1:.2f}(+{2:.2f})".format(
            _now_ms_str(), new_avail, new_avail - prev_avail))
        _append_swap_ms_log({
            "event": "account_callback",
            "code": str(BUY_CODE or (BUY_BASKET[0] if BUY_BASKET else "")),
            "order_id": "",
            "traded_vol": 0,
            "traded_px": 0.0,
            "available": new_avail,
            "delta_ms": _swap_delta_ms(st),
            "dry_run": DRY_RUN,
        })
        _dispatch_tick_safe(ContextInfo, "account_callback")
    except Exception as e:
        _log("ERR account_callback: {0}".format(e))



def _apply_config_and_runtime_setup(ContextInfo, st, from_init=True, preserve_session=False):
    pb_errs = _check_param_block_integrity()
    if pb_errs:
        st["config_blocked"] = True
        st["config_errors"] = list(pb_errs)
        _log("!!!!!! [HARD BLOCK 顶部参数块漏贴/损坏, 全策略已0.1秒硬拦截拒单] !!!!!!")
        for pe in pb_errs:
            _log("  [参数块损坏] {0}".format(pe))
        _log("请完整重新复制粘贴顶部参数区(含首行 _PARAM_BLOCK_START_GUARD 至尾行 _PARAM_BLOCK_END_GUARD)后重启!")
        return False

    st["date"] = TRADE_DATE
    st["date_warned"] = False
    st["idle_window_logged"] = False
    if not preserve_session:
        st["start_hhmmss"] = _hhmmss_int()
        st["init_avail_cash"] = _get_avail_cash()
        st["last_avail_cash"] = st["init_avail_cash"]

    cfg_errs, cfg_warns = _validate_config()
    for w in cfg_warns:
        _log(w)
    if cfg_errs:
        st["config_blocked"] = True
        st["config_errors"] = list(cfg_errs)
        _log("!!!!!! [HARD BLOCK 启动参数校验失败, 全策略已硬拦截拒单] !!!!!!")
        for e in cfg_errs:
            _log("  [参数错误] {0}".format(e))
        _log("请立即核对并修正顶部参数区后重新启动策略!")
        return False

    st["config_blocked"] = False
    st["config_errors"] = []

    if not DRY_RUN:
        for c in [BUY_CODE] + list(BUY_BASKET or []):
            if c:
                bslot = _get_buy_slot(c, is_basket=(c in (BUY_BASKET or []) and BUY_MODE == "BASKET"))
                _snapshot_terminal_oids(c, bslot["handled_oids"])
        for c in _get_all_sell_codes():
            sslot = _get_sell_slot(c, is_basket=(c != SELL_CODE))
            _snapshot_terminal_oids(c, sslot["handled_oids"])

    prior_sold_amt_total = 0.0
    for c in _get_all_sell_codes():
        tot, can, pos_ok = _get_pos_volumes_safe(c)
        if not DRY_RUN:
            sv, sa, sv_ok = _get_sold_progress_safe(c)
            base_sv = sv if sv_ok else None
            base_sa = sa if sv_ok else None
            sslot = _get_sell_slot(c, is_basket=(c != SELL_CODE))
            sslot["base_sold_vol"] = base_sv
            st["swap_base_sold_vol"][c] = base_sv
            st["swap_base_sold_amt"][c] = base_sa
            if sv_ok and sv > 0:
                st["swap_prior_sold_today"] = True
                prior_sold_amt_total += sa
            if pos_ok and tot > 0:
                sslot["saw_pos"] = True
                sslot["peak_pos"] = max(int(sslot.get("peak_pos", 0)), tot)
        if pos_ok and (tot > 0 or can > 0):
            st["swap_saw_old_pos"] = True
            st["swap_peak_pos"][c] = max(int(st["swap_peak_pos"].get(c, 0)), tot)

    if (not DRY_RUN) and (BUY_MODE != "TAIL_DIRECT" or SELL_1455_MODE == "FORCE_1454_SWAP") and BUY_SWAP_INCREMENTAL and _has_swap_config():
        buy_chk = [c for c in (BUY_BASKET or []) if c] if BUY_MODE == "BASKET" else ([BUY_CODE] if BUY_CODE else [])
        seen_ib = {}
        prior_bought_tot = 0.0
        live_commit_tot = 0.0
        for bc_i in buy_chk:
            if bc_i in seen_ib:
                continue
            seen_ib[bc_i] = True
            rst_i = _inspect_buy_restart_state(bc_i, BUY_TAG)
            if rst_i["ok"]:
                prior_bought_tot += rst_i["prior_amt"]
                live_commit_tot += rst_i["live_partial_amt"] + rst_i["live_rem_gross"]
        st["init_prior_bought_amt"] = prior_bought_tot
        st["init_live_buy_commit"] = live_commit_tot
        if prior_sold_amt_total > 0.0:
            st["init_prior_sold_amt"] = prior_sold_amt_total
    if (not DRY_RUN) and BUY_MODE == "BASKET" and BUY_BASKET:
        _av0, _frz0, _ok_frz0 = _get_avail_and_frozen_safe()
        if _ok_frz0 and (_frz0 is not None):
            _kb0, _ob0, _brk0 = _calc_basket_frozen_breakdown(BUY_BASKET)
            if _brk0:
                st["basket_opaque_ext_frozen"] = max(0.0, _frz0 - _kb0 - _ob0)

    if BUY_MODE != "NONE":
        buy_targets = [c for c in (BUY_BASKET or []) if c] if BUY_MODE == "BASKET" else ([BUY_CODE] if BUY_CODE else [])
        sell_set = set(_get_all_sell_codes())
        for bc in buy_targets:
            if bc in sell_set:
                _log("WARN 买卖标的重叠({0}): 旧仓未清前将自动锁买!".format(bc))

    _d4b_sub_codes = [str(it[0]) for it in (TAIL_D4B_CANDS or []) if isinstance(it, (list, tuple)) and len(it) >= 1 and it[0]]
    subs = _dedup_nonempty_codes([BUY_CODE, SELL_CODE] + list(BUY_BASKET or []) + list(SELL_BASKET or []) + _d4b_sub_codes)
    _subscribe_realtime_quotes(ContextInfo, subs)

    st["initialized"] = True
    cancel_hhmm = _resolve_buy_cancel_hhmm()
    buy_desc = "{0}:{1}".format(BUY_MODE, ",".join(BUY_BASKET) if BUY_MODE == "BASKET" else (BUY_CODE or "无"))
    sell_desc = "{0}({1})".format(SELL_CODE or "无", SELL_STRATEGY)
    if SELL_BASKET:
        sell_desc = "{0}+BASKET[{1}]({2})".format(sell_desc, ",".join(SELL_BASKET), SELL_BASKET_MODE)
    if SELL_CODE and SELL_1430_ZHA_BAN_RUN and SELL_1430_REQUIRE_1030_ZT and st["start_hhmmss"] > 103500:
        _log("WARN 启动时间晚于10:35且SELL_1430_REQUIRE_1030_ZT=True, 若10:30已封板请改False启用炸板抢跑")
    if from_init or BUY_MODE != "NONE" or SELL_CODE or SELL_BASKET:
        _log("启动完成({0}自动JSON版) | DRY_RUN={1} | AUTO_JSON={2} | DATE={3} | SELL={4} | BUY={5} | PRE_BURY={6} | INC_SWAP={7} | BK_CHASE={8} | CANCEL={9}".format(
            SYSTEM_VERSION, DRY_RUN, AUTO_JSON_ENABLED, TRADE_DATE, sell_desc, buy_desc, BUY_OPEN_PRE_BURY, BUY_SWAP_INCREMENTAL, BUY_BREAKOUT_CHASE_ONCE, cancel_hhmm))
        if BUY_MODE == "NONE":
            buy_card = "今日无早盘买单(空仓)"
        elif BUY_MODE == "BREAKOUT":
            est_pc_b = _round2(BUY_LIMIT_PX / (1.0 + _limit_ratio(BUY_CODE))) if (BUY_LIMIT_PX > 0.0 and BUY_CODE) else 0.0
            trig_pct_s = "{0:+.2f}%".format((BUY_TRIGGER_PX / est_pc_b - 1.0) * 100.0) if (est_pc_b > 0.0 and BUY_TRIGGER_PX > 0.0) else "待盘口"
            buy_card = "突破买 {0}({1}, 触发涨幅={2}, {3}撤单)".format(BUY_CODE, BUY_STRATEGY, trig_pct_s, cancel_hhmm)
        elif BUY_MODE == "TAIL_DIRECT":
            buy_card = "尾盘14:55独立四板 {0}({1})".format(BUY_CODE, BUY_STRATEGY)
        elif BUY_MODE == "BASKET":
            buy_card = "反攻篮子[{0}](上限+{1:.1f}%)".format(",".join(BUY_BASKET), BUY_BASKET_MAX_CHASE_PCT)
        else:
            buy_card = "开盘直买 {0}({1}, 预埋+1.5%/上限+{2:.1f}%)".format(BUY_CODE, BUY_STRATEGY, BUY_OPEN_MAX_CHASE_PCT)
        if SELL_CODE or SELL_BASKET:
            s_tgt = SELL_CODE if SELL_CODE else "篮子[{0}]".format(",".join(SELL_BASKET))
            if BUY_MODE == "BREAKOUT" and _safe_float(SELL_LINKED_BO_WARN_PCT, -1.0) >= 0.0:
                sell_card = "{0}({1}) 走BREAKOUT条件联动(新票距触发<={2:.1f}%再急卖, 平时维持原守卫)".format(s_tgt, SELL_STRATEGY, SELL_LINKED_BO_WARN_PCT)
            elif SELL_1455_MODE == "FORCE_1454_SWAP":
                sell_card = "{0}({1}) 走14:54尾盘四板联动换仓({2}+{3}s梯追/{4}s硬清)".format(s_tgt, SELL_STRATEGY, SELL_OPEN_INIT_LEVEL, SELL_CHASE_STEP_SEC, SELL_HARD_FLOOR_SEC)
            elif SELL_OPEN_INIT_LEVEL == "prebury":
                sell_card = "{0}({1}) 走09:26防跌停预埋({2}s梯追/{3}s硬清)".format(s_tgt, SELL_STRATEGY, SELL_CHASE_STEP_SEC, SELL_HARD_FLOOR_SEC)
            else:
                up_tag = "+上行{0}s".format(SELL_OPEN_UPTREND_MAX_SEC) if _safe_int(SELL_OPEN_UPTREND_MAX_SEC, 0) > 0 else ""
                sell_card = "{0}({1}) 走09:30+{2}s{3}挂{4}({5}s梯追/{6}s硬清)".format(
                    s_tgt, SELL_STRATEGY, SELL_OPEN_DELAY_SEC, up_tag, SELL_OPEN_INIT_LEVEL, SELL_CHASE_STEP_SEC, SELL_HARD_FLOOR_SEC)
        else:
            sell_card = "无卖出任务"
        if BUY_MODE == "TAIL_DIRECT":
            tail_card = "14:55尾盘直买{0}".format(BUY_CODE)
        elif TAIL_D4B_CANDS:
            _d4b_cs = ",".join(str(it[0]) for it in TAIL_D4B_CANDS if isinstance(it, (list, tuple)) and len(it) >= 1 and it[0])
            tail_card = "原生尾盘四板待命[{0}](换手>={1:.1f}%,换仓={2})".format(_d4b_cs, _safe_nonneg_float(TAIL_D4B_REAL_TURN_MIN, 40.0), bool(TAIL_D4B_PARK_SWAP))
        else:
            tail_card = "尾盘卖法={0}".format(SELL_1455_MODE) if SELL_CODE else "无尾盘单"
        _log("[今日任务卡] 买={0} | 卖={1} | 尾盘={2}".format(buy_card, sell_card, tail_card))
    return True


def _try_load_auto_json(ContextInfo, st, from_init=False):
    try:
        return _try_load_auto_json_inner(ContextInfo, st, from_init=from_init)
    except Exception as _ej:
        _v25_log_reject_once(st, "EXC:" + type(_ej).__name__, "[AUTO_JSON] 加载异常(已拦截保护, 下秒重试): {0}".format(_ej))
        return False


def _try_load_auto_json_inner(ContextInfo, st, from_init=False):
    if not AUTO_JSON_ENABLED:
        st["auto_json_resolved"] = True
        return False
    if st.get("auto_json_resolved"):
        return False
    if AUTO_JSON_MANUAL_OVERRIDE:
        st["auto_json_resolved"] = True
        _log("[AUTO_JSON] AUTO_JSON_MANUAL_OVERRIDE=True, 以手工参数优先运行 (跳过JSON)")
        return False
    m_buy = bool(st.get("auto_json_manual_buy"))
    m_sell = bool(st.get("auto_json_manual_sell"))
    if m_buy and m_sell:
        st["auto_json_resolved"] = True
        _log("[AUTO_JSON] 检测到手工买卖参数已填, 以手工参数优先覆盖JSON!")
        return False

    hhmmss = _hhmmss_int()
    today_str = _today_str()
    if hhmmss < 92500:
        if not st.get("auto_json_pre0925_logged"):
            st["auto_json_pre0925_logged"] = True
            _log("[AUTO_JSON] 当前未到 09:25:00 信号加载窗口, 等待中...")
        return False
    if hhmmss >= 150000:
        st["auto_json_resolved"] = True
        return False

    if (not AUTO_JSON_PATH) or (not os.path.exists(AUTO_JSON_PATH)):
        if not st.get("auto_json_wait_logged"):
            st["auto_json_wait_logged"] = True
            _log("[AUTO_JSON] 暂未发现信号文件 {0}, 等待今日JSON落盘...".format(AUTO_JSON_PATH))
        return False

    payload, read_err = _v25_read_json_tolerant(AUTO_JSON_PATH)
    if payload is None:
        _v25_log_reject_once(st, "READ_ERR:" + str(read_err),
                             "[AUTO_JSON] 读取/解析JSON失败(下秒重试): {0}".format(read_err))
        return False

    ok_v, err_code, err_msg = _v25_validate_json_payload(
        payload, today_str, check_buy=False, check_sell=(not m_sell)
    )
    if not ok_v:
        sig_d = str(payload.get("trade_date") or "")
        gen_d = str(payload.get("generated_at_cst") or "")
        sig_k = str(payload.get("signal_id") or "")
        _v25_log_reject_once(st, "{0}|{1}|{2}|{3}".format(err_code, sig_d, gen_d, sig_k), err_msg)
        return False

    sig_id = str(payload.get("signal_id") or "").strip()
    buy_cfg = payload.get("buy") if isinstance(payload.get("buy"), dict) else {}
    sell_cfg = payload.get("sell") if isinstance(payload.get("sell"), dict) else {}

    eff_buy_mode = str(buy_cfg.get("BUY_MODE") or "NONE") if (not m_buy) else BUY_MODE
    eff_sell_code = str(sell_cfg.get("SELL_CODE") or "") if (not m_sell) else SELL_CODE
    eff_sell_basket = list(sell_cfg.get("SELL_BASKET") or []) if (not m_sell) else list(SELL_BASKET or [])
    has_json_sell = (not m_sell) and (bool(eff_sell_code) or bool([c for c in eff_sell_basket if c]))

    buy_blocked_dup = False
    if (not m_buy) and eff_buy_mode != "NONE":
        if _v25_is_signal_consumed(sig_id, DRY_RUN):
            buy_blocked_dup = True
            _log("[AUTO_JSON] 铁锁3幂等拦截: signal_id={0} 已消费, 拒绝重复加载买入(重启防重买)!".format(sig_id))
            eff_buy_mode = "NONE"
            if (not m_sell) and str(sell_cfg.get("SELL_1455_MODE") or "") == "FORCE_1454_SWAP":
                _sc_dup = str(sell_cfg.get("SELL_CODE") or "").strip()
                _sv_dup, _sa_dup, _sv_ok = _get_sold_progress_safe(_sc_dup) if ((not DRY_RUN) and _sc_dup) else (0, 0.0, True)
                _has_s_dup, _ok_s_dup = _has_order_with_statuses_safe(_sc_dup, SELL_TAG, _ACTIVE_OR_UNKNOWN_STATUSES) if ((not DRY_RUN) and _sc_dup) else (False, True)
                if (not _sv_ok) or (not _ok_s_dup) or (_sv_dup == 0 and (not _has_s_dup)):
                    _log("[AUTO_JSON] 幂等拦截重复14:54换仓信号(未曾发卖/无法确认), 同步拦截FORCE_1454_SWAP防空清停泊仓!")
                    sell_cfg = {}
                    has_json_sell = False

    buy_blocked_win = False
    if (not m_buy) and eff_buy_mode in ("OPEN_DIRECT", "BASKET"):
        if hhmmss > 93030:
            buy_blocked_win = True
            _log("[AUTO_JSON] 铁锁4时窗拦截: 当前时间 {0:06d} 已超过 09:30:30, 拒绝对 {1} 补发过时开盘直买!".format(
                hhmmss, eff_buy_mode))
            eff_buy_mode = "NONE"
    elif (not m_buy) and eff_buy_mode == "TAIL_DIRECT":
        _ok_gt, _gen_hms = _v25_parse_gen_cst(payload.get("generated_at_cst"), today_str)
        _is_tail_sw_i = (not m_sell) and _is_tail_1454_swap_payload(buy_cfg, sell_cfg)
        if (not _ok_gt) or _gen_hms < 145400 or hhmmss > 145940:
            buy_blocked_win = True
            _log("[AUTO_JSON] 铁锁4时窗拦截: TAIL_DIRECT 仅限 14:54:00至14:59:40 且信号时间>=14:54:00 (当前={0:06d}, 信号={1})!".format(
                hhmmss, _gen_hms))
            eff_buy_mode = "NONE"
            if _is_tail_sw_i:
                sell_cfg = {}
                has_json_sell = False
        elif hhmmss < 145400:
            return False
        else:
            if _has_morning_buy_activity(st):
                buy_blocked_win = True
                _log("[AUTO_JSON] TAIL_DIRECT 拦截: 当日早盘已有买入记录, 严禁双仓!")
                eff_buy_mode = "NONE"
                if _is_tail_sw_i:
                    sell_cfg = {}
                    has_json_sell = False
            elif _is_tail_sw_i:
                _sw_ok_i, _sw_rsn_i = _is_broker_ready_for_1454_swap_safe(sell_cfg.get("SELL_CODE"))
                if not _sw_ok_i:
                    _is_tr_sw = (
                        _sw_rsn_i in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                        or _sw_rsn_i.startswith("EXC:")
                        or _sw_rsn_i.startswith("HAS_ACTIVE_ORD:")
                    )
                    if _is_tr_sw:
                        _v25_log_reject_once(st, "TAIL_SWAP_COLD_WAIT:" + _sw_rsn_i,
                                             "[AUTO_JSON] TAIL_DIRECT 14:54联动换仓等待柜台就绪({0}), 下秒重试".format(_sw_rsn_i))
                        return False
                    buy_blocked_win = True
                    _log("[AUTO_JSON] TAIL_DIRECT 14:54联动换仓拦截({0}), 严禁T+0或双仓!".format(_sw_rsn_i))
                    eff_buy_mode = "NONE"
                    sell_cfg = {}
                    has_json_sell = False
            else:
                _emp_ok_i, _emp_rsn_i = _is_broker_account_empty_safe()
                if not _emp_ok_i:
                    _is_tr_i = (
                        _emp_rsn_i in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                        or _emp_rsn_i.startswith("EXC:")
                        or _emp_rsn_i.startswith("HAS_ACTIVE_ORD:")
                    )
                    if _is_tr_i:
                        _v25_log_reject_once(st, "TAIL_COLD_WAIT:" + _emp_rsn_i,
                                             "[AUTO_JSON] TAIL_DIRECT 等待柜台就绪({0}), 下秒重试".format(_emp_rsn_i))
                        return False
                    buy_blocked_win = True
                    _log("[AUTO_JSON] TAIL_DIRECT 拦截: 账户非空({0}), 严禁双仓!".format(_emp_rsn_i))
                    eff_buy_mode = "NONE"
    elif (not m_buy) and eff_buy_mode == "BREAKOUT":
        b_cancel = _safe_int(buy_cfg.get("BUY_CANCEL_HHMM"), 0)
        b_strat = str(buy_cfg.get("BUY_STRATEGY") or "s_2to3")
        if b_cancel <= 0:
            b_cancel = 1130 if b_strat in ("s_1to2", "s_high") else 1030
        if hhmmss >= b_cancel * 100:
            buy_blocked_win = True
            _log("[AUTO_JSON] 铁锁4时窗拦截: 当前时间 {0:06d} 已过突破单撤单线 {1}, 拒绝加载!".format(
                hhmmss, b_cancel))
            eff_buy_mode = "NONE"

    if (not m_buy) and (not buy_blocked_dup) and (not buy_blocked_win):
        ok_vb, err_cb, err_mb = _v25_validate_json_payload(
            payload, today_str, check_buy=True, check_sell=False
        )
        if not ok_vb:
            sig_d = str(payload.get("trade_date") or "")
            gen_d = str(payload.get("generated_at_cst") or "")
            _v25_log_reject_once(st, "{0}|{1}|{2}|{3}".format(err_cb, sig_d, gen_d, sig_id), err_mb)
            return False

    if (buy_blocked_dup or buy_blocked_win) and (not has_json_sell) and (not m_sell):
        st["auto_json_resolved"] = True
        st["auto_json_signal_id"] = sig_id
        return False

    _v25_apply_payload_to_globals(
        today_str=today_str,
        buy_cfg=buy_cfg,
        sell_cfg=sell_cfg,
        inject_buy=(not m_buy),
        inject_sell=(not m_sell),
        force_buy_none=(buy_blocked_dup or buy_blocked_win),
    )

    if not _apply_config_and_runtime_setup(ContextInfo, st, from_init=from_init):
        st["auto_json_resolved"] = True
        return False

    if (not m_buy) and BUY_MODE != "NONE":
        buy_summary = "{0}:{1}".format(
            BUY_MODE,
            ",".join(BUY_BASKET) if BUY_MODE == "BASKET" else (BUY_CODE or "NONE"),
        )
        _v25_mark_signal_consumed(sig_id, today_str, DRY_RUN, buy_summary)
        st["auto_json_buy_loaded"] = True

    st["auto_json_loaded"] = True
    st["auto_json_resolved"] = True
    st["auto_json_signal_id"] = sig_id
    if BUY_MODE == "TAIL_DIRECT":
        st["auto_json_tail_loaded"] = True

    buy_desc = "{0}:{1}".format(
        BUY_MODE,
        ",".join(BUY_BASKET) if BUY_MODE == "BASKET" else (BUY_CODE or "无"),
    )
    if m_buy:
        buy_desc += "[手工优先]"
    sell_desc = "{0}({1})".format(SELL_CODE or "无", SELL_STRATEGY)
    if SELL_BASKET:
        sell_desc = "{0}+BASKET[{1}]".format(sell_desc, ",".join(SELL_BASKET))
    if m_sell:
        sell_desc += "[手工优先]"
    _log("[AUTO_JSON] 已于 {0} 加载今日信号 id={1} | BUY={2} | SELL={3} (DRY_RUN={4}) [{5}]".format(
        datetime.now().strftime("%H:%M:%S"), sig_id, buy_desc, sell_desc, DRY_RUN, SYSTEM_VERSION))
    return True


def _is_tail_1454_swap_payload(buy_cfg, sell_cfg):
    """Return True strictly for authorized 14:54 manual_park -> s_duli_4b rolling swap payloads."""
    if (not isinstance(buy_cfg, dict)) or (not isinstance(sell_cfg, dict)):
        return False
    if str(buy_cfg.get("BUY_MODE") or "") != "TAIL_DIRECT" or str(buy_cfg.get("BUY_STRATEGY") or "") != "s_duli_4b":
        return False
    if not bool(buy_cfg.get("BUY_SWAP_INCREMENTAL")):
        return False
    if str(sell_cfg.get("SELL_1455_MODE") or "") != "FORCE_1454_SWAP":
        return False
    s_code = str(sell_cfg.get("SELL_CODE") or "").strip()
    b_code = str(buy_cfg.get("BUY_CODE") or "").strip()
    if (not s_code) or (not b_code) or _code6(s_code) == _code6(b_code):
        return False
    if sell_cfg.get("SELL_BASKET"):
        return False
    return True


def _has_morning_buy_activity(st):
    """Return True if any morning single/basket buy slot already sent, filled, or completed."""
    bs = st.get("buy_single") or {}
    if bs.get("sent") or bs.get("done") or _safe_nonneg_float(bs.get("filled_amt_acc"), 0.0) > 0.0 or int(bs.get("swap_filled_shares", 0)) > 0:
        return True
    for sl in (st.get("buy_basket") or {}).values():
        if isinstance(sl, dict) and (sl.get("sent") or sl.get("done") or _safe_nonneg_float(sl.get("filled_amt_acc"), 0.0) > 0.0 or int(sl.get("swap_filled_shares", 0)) > 0):
            return True
    return False


def _try_load_auto_json_tail(ContextInfo, st):
    """14:54:00-14:59:40 safe hot-reload strictly for empty-account TAIL_DIRECT (s_duli_4b) signals."""
    try:
        hhmmss = _hhmmss_int()
        if hhmmss < 145400 or hhmmss > 145940:
            return False
        if (not AUTO_JSON_PATH) or (not os.path.exists(AUTO_JSON_PATH)):
            return False
        try:
            cur_mt = float(os.path.getmtime(AUTO_JSON_PATH))
        except Exception:
            return False
        if cur_mt > 0.0 and cur_mt == float(st.get("auto_json_tail_mtime") or 0.0):
            return False
        payload, read_err = _v25_read_json_tolerant(AUTO_JSON_PATH)
        if payload is None:
            return False
        today_str = _today_str()
        if str(payload.get("trade_date") or "").strip() != today_str:
            st["auto_json_tail_mtime"] = cur_mt
            return False
        sig_id = str(payload.get("signal_id") or "").strip()
        if (not sig_id) or sig_id == st.get("auto_json_signal_id") or sig_id == st.get("auto_json_tail_skip_sig"):
            st["auto_json_tail_mtime"] = cur_mt
            return False
        buy_cfg = payload.get("buy") if isinstance(payload.get("buy"), dict) else {}
        sell_cfg = payload.get("sell") if isinstance(payload.get("sell"), dict) else {}
        if str(buy_cfg.get("BUY_MODE") or "") != "TAIL_DIRECT" or str(buy_cfg.get("BUY_STRATEGY") or "") != "s_duli_4b":
            st["auto_json_tail_mtime"] = cur_mt
            return False
        is_tail_sw = _is_tail_1454_swap_payload(buy_cfg, sell_cfg)
        ok_gt, gen_hms = _v25_parse_gen_cst(payload.get("generated_at_cst"), today_str)
        if (not ok_gt) or gen_hms < 145400:
            st["auto_json_tail_skip_sig"] = sig_id
            st["auto_json_tail_mtime"] = cur_mt
            _log("[AUTO_JSON][TAIL] 拒绝过早尾盘信号 id={0} (generated_at_cst须>=14:54:00)".format(sig_id))
            return False
        if _v25_is_signal_consumed(sig_id, DRY_RUN):
            st["auto_json_tail_skip_sig"] = sig_id
            st["auto_json_tail_mtime"] = cur_mt
            _log("[AUTO_JSON][TAIL] 铁锁3幂等拦截: signal_id={0} 已消费, 拒绝重复尾盘买入!".format(sig_id))
            return False
        if _has_morning_buy_activity(st):
            st["auto_json_tail_skip_sig"] = sig_id
            st["auto_json_tail_mtime"] = cur_mt
            _log("[AUTO_JSON][TAIL] 早盘已有买入记录, 严禁尾盘独立四板双仓! id={0}".format(sig_id))
            return False
        if is_tail_sw:
            if st.get("auto_json_manual_sell") and _code6(SELL_CODE) != _code6(sell_cfg.get("SELL_CODE")):
                st["auto_json_tail_skip_sig"] = sig_id
                st["auto_json_tail_mtime"] = cur_mt
                _log("[AUTO_JSON][TAIL] 手工卖单配置与14:54换仓目标不一致, 拒绝加载! id={0}".format(sig_id))
                return False
            gate_ok, gate_reason = _is_broker_ready_for_1454_swap_safe(sell_cfg.get("SELL_CODE"))
        else:
            gate_ok, gate_reason = _is_broker_account_empty_safe()
        if not gate_ok:
            is_transient = (
                gate_reason in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                or gate_reason.startswith("EXC:")
                or gate_reason.startswith("HAS_ACTIVE_ORD:")
            )
            if is_transient:
                _v25_log_reject_once(st, "TAIL_WAIT:{0}|{1}".format(gate_reason, sig_id),
                                     "[AUTO_JSON][TAIL] 等待柜台就绪({0}), 下秒重试 id={1}".format(gate_reason, sig_id))
            else:
                st["auto_json_tail_skip_sig"] = sig_id
                st["auto_json_tail_mtime"] = cur_mt
                _log("[AUTO_JSON][TAIL] 账户核验未通过({0}), 拒绝加载尾盘独立四板! id={1}".format(gate_reason, sig_id))
            return False
        ok_vb, err_cb, err_mb = _v25_validate_json_payload(payload, today_str, check_buy=True, check_sell=is_tail_sw)
        if not ok_vb:
            st["auto_json_tail_mtime"] = cur_mt
            _v25_log_reject_once(st, "TAIL:{0}|{1}".format(err_cb, sig_id), err_mb)
            return False
        g = globals()
        snap_keys = list(_V25_BUY_STR_KEYS) + list(_V25_BUY_FLOAT_KEYS) + list(_V25_BUY_INT_KEYS) + list(_V25_BUY_BOOL_KEYS) + ["BUY_BASKET", "BUY_BASKET_REF"]
        if is_tail_sw:
            snap_keys = snap_keys + list(_V25_SELL_STR_KEYS) + list(_V25_SELL_FLOAT_KEYS) + list(_V25_SELL_INT_KEYS) + list(_V25_SELL_BOOL_KEYS) + ["SELL_BASKET", "SELL_BASKET_REF"]
        snap_bak = dict((k, list(g[k]) if isinstance(g.get(k), list) else (dict(g[k]) if isinstance(g.get(k), dict) else g.get(k))) for k in snap_keys)
        st_bak_keys = (
            "buy_single", "buy_basket", "sell_single", "sell_basket", "config_blocked", "config_errors",
            "init_avail_cash", "last_avail_cash", "init_prior_bought_amt", "init_live_buy_commit",
            "init_prior_sold_amt", "swap_saw_old_pos", "swap_prior_sold_today", "swap_zero_streak",
            "swap_cleared_ts", "swap_old_est_proceeds", "wait_swap_logged", "swap_cash_wait_logged",
            "swap_peak_pos", "swap_base_sold_vol", "swap_base_sold_amt",
        )
        st_bak = dict((k, dict(st[k]) if isinstance(st.get(k), dict) else (list(st[k]) if isinstance(st.get(k), list) else st.get(k))) for k in st_bak_keys)
        _v25_apply_payload_to_globals(
            today_str=today_str, buy_cfg=buy_cfg, sell_cfg=(sell_cfg if is_tail_sw else {}),
            inject_buy=True, inject_sell=is_tail_sw, force_buy_none=False,
            reset_buy_defaults=True, reset_sell_defaults=is_tail_sw,
        )
        st["buy_single"] = _new_buy_slot()
        st["buy_basket"] = {}
        st["wait_cash_logged"] = False
        if is_tail_sw:
            st["sell_single"] = _new_sell_slot()
            st["sell_basket"] = {}
            cur_av_sw = _get_avail_cash()
            st["init_avail_cash"] = cur_av_sw
            st["last_avail_cash"] = cur_av_sw
            st["init_prior_bought_amt"] = 0.0
            st["init_live_buy_commit"] = 0.0
            st["init_prior_sold_amt"] = 0.0
            st["swap_saw_old_pos"] = False
            st["swap_prior_sold_today"] = False
            st["swap_zero_streak"] = 0
            st["swap_cleared_ts"] = 0
            st["swap_old_est_proceeds"] = 0.0
            st["wait_swap_logged"] = False
            st["swap_cash_wait_logged"] = False
            st["swap_peak_pos"] = {}
            st["swap_base_sold_vol"] = {}
            st["swap_base_sold_amt"] = {}
        if not _apply_config_and_runtime_setup(ContextInfo, st, from_init=False, preserve_session=True):
            for k, v in snap_bak.items():
                g[k] = v
            for k, v in st_bak.items():
                st[k] = v
            st["auto_json_tail_skip_sig"] = sig_id
            st["auto_json_tail_mtime"] = cur_mt
            return False
        _v25_mark_signal_consumed(sig_id, today_str, DRY_RUN, "TAIL_DIRECT:{0}".format(BUY_CODE))
        st["auto_json_buy_loaded"] = True
        st["auto_json_tail_loaded"] = True
        st["auto_json_tail_mtime"] = cur_mt
        st["auto_json_signal_id"] = sig_id
        sw_tag = " | SELL=FORCE_1454_SWAP:{0}".format(SELL_CODE) if is_tail_sw else ""
        _log("[AUTO_JSON][TAIL] 已于 {0} 热加载独立四板尾盘信号 id={1} | BUY=TAIL_DIRECT:{2}{3} (DRY_RUN={4}) [{5}]".format(
            datetime.now().strftime("%H:%M:%S"), sig_id, BUY_CODE, sw_tag, DRY_RUN, SYSTEM_VERSION))
        return True
    except Exception as _et:
        _v25_log_reject_once(st, "TAIL_EXC:" + type(_et).__name__, "[AUTO_JSON][TAIL] 热加载异常(已拦截): {0}".format(_et))
        return False


def _has_broker_morning_buy_safe():
    """Query ORDER/DEAL strictly for any morning buy order/deal today (handles mid-day restart)."""
    if DRY_RUN:
        return (False, "DRY_RUN_NO_BROKER_BUY")
    try:
        ord_list = get_trade_detail_data(ACCOUNT_ID, "stock", "ORDER")
        if not isinstance(ord_list, (list, tuple)):
            return (True, "ORD_QUERY_FAIL")
        for o in ord_list:
            st_v = _safe_int(getattr(o, "m_nOrderStatus", None), None)
            op_v = _safe_int(getattr(o, "m_nOpType", None), -1)
            off_v = _safe_int(getattr(o, "m_nOffsetFlag", None), -1)
            rmk_v = str(getattr(o, "m_strRemark", "") or "")
            tr_v = max(
                _safe_int(getattr(o, "m_nVolumeTraded", 0), 0),
                _safe_int(getattr(o, "m_nTradedVolume", 0), 0),
            )
            is_buy_o = (op_v == 23) or (off_v == 48) or (BUY_TAG in rmk_v)
            if is_buy_o and (st_v is None or st_v in _ACTIVE_OR_FILLED_STATUSES or tr_v > 0):
                return (True, "HAS_MORNING_BUY_ORD:{0}:{1}".format(_code6(getattr(o, "m_strInstrumentID", "")), st_v))
        deal_list = get_trade_detail_data(ACCOUNT_ID, "stock", "DEAL")
        if not isinstance(deal_list, (list, tuple)):
            return (True, "DEAL_QUERY_FAIL")
        for d in deal_list:
            op_d = _safe_int(getattr(d, "m_nOpType", None), -1)
            off_d = _safe_int(getattr(d, "m_nOffsetFlag", None), -1)
            rmk_d = str(getattr(d, "m_strRemark", "") or "")
            vol_d = _safe_int(getattr(d, "m_nVolume", 0), 0)
            is_buy_d = (op_d == 23) or (off_d == 48) or (BUY_TAG in rmk_d)
            if is_buy_d and vol_d > 0:
                return (True, "HAS_MORNING_BUY_DEAL:{0}:{1}".format(_code6(getattr(d, "m_strInstrumentID", "")), vol_d))
        return (False, "NO_BROKER_BUY")
    except Exception as e:
        _log("ERR _has_broker_morning_buy_safe: {0}".format(e))
        return (True, "EXC:{0}".format(type(e).__name__))


def _log_native_tail_once(st, key, msg):
    if st.get("native_tail_d4b_last_log_key") != key:
        st["native_tail_d4b_last_log_key"] = key
        _log(msg)


def _maybe_trigger_native_tail_d4b(ContextInfo, st):
    """V25.5 self-contained 09:25 morning-paste tail s_duli_4b conditional order (runs even when AUTO_JSON_ENABLED=False)."""
    if st.get("native_tail_d4b_done"):
        return False
    cands = list(TAIL_D4B_CANDS or [])
    if not cands:
        return False
    hhmmss = _hhmmss_int()
    if hhmmss < 145400 or hhmmss > 145730:
        return False
    if BUY_MODE == "TAIL_DIRECT":
        st["native_tail_d4b_done"] = True
        return False
    if _has_morning_buy_activity(st):
        st["native_tail_d4b_done"] = True
        _log("[NATIVE_TAIL_D4B] 拦截: 当日内存状态已有早盘买入记录, 严禁双仓!")
        return False
    if BUY_MODE != "NONE" and _has_pending_buy_task():
        _log_native_tail_once(st, "WAIT_MORNING_BUY_PENDING", "[NATIVE_TAIL_D4B] 暂缓: 早盘买入任务({0})尚未结束".format(BUY_MODE))
        return False

    is_park_swap = bool(TAIL_D4B_PARK_SWAP)
    s_pc = 0.0
    s_zt = 0.0
    if is_park_swap:
        # If user already manually sold the park stock before 14:54, gracefully fall back to empty-cash mode!
        emp_chk, _emp_chk_rsn = _is_broker_account_empty_safe()
        if emp_chk:
            has_bb0, bb0_rsn = _has_broker_morning_buy_safe()
            if has_bb0:
                if bb0_rsn in ("ORD_QUERY_FAIL", "DEAL_QUERY_FAIL") or bb0_rsn.startswith("EXC:"):
                    _log_native_tail_once(st, "WAIT_BB0:" + bb0_rsn, "[NATIVE_TAIL_D4B] 早盘买单核验瞬断({0}), 下秒重试".format(bb0_rsn))
                    return False
                st["native_tail_d4b_done"] = True
                _log("[NATIVE_TAIL_D4B] 拦截: 柜台已有早盘买入记录({0}), 严禁双仓!".format(bb0_rsn))
                return False
            is_park_swap = False
            _log_native_tail_once(st, "PARK_ALREADY_EMPTY", "[NATIVE_TAIL_D4B] 检测到原停泊仓已提前清仓为空仓, 自动切换空仓14:54:50尾盘直买模式")
    if (not is_park_swap) and hhmmss < 145450:
        return False
    if is_park_swap:
        if hhmmss >= 145630:
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 已过14:56:30停泊换仓安全截止窗, 放弃今日尾盘换仓")
            return False
        if (not SELL_CODE) or bool(SELL_BASKET):
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: TAIL_D4B_PARK_SWAP=True 但 SELL_CODE 为空或含 SELL_BASKET")
            return False
        sw_ok, sw_rsn = _is_broker_ready_for_1454_swap_safe(SELL_CODE)
        if not sw_ok:
            is_tr_sw = (
                sw_rsn in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "DEAL_QUERY_FAIL", "POS_DIRTY_VOL")
                or sw_rsn.startswith("EXC:")
                or sw_rsn.startswith("HAS_ACTIVE_ORD:")
            )
            if is_tr_sw:
                _log_native_tail_once(st, "WAIT_SW:" + sw_rsn, "[NATIVE_TAIL_D4B] 等待停泊仓柜台就绪({0}), 下秒重试".format(sw_rsn))
                return False
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: 停泊仓14:54换仓核验未通过({0}), {1} 保持不动!".format(sw_rsn, SELL_CODE))
            return False
        s_ticks = _get_ticks_safe(ContextInfo, [SELL_CODE])
        stk = _get_fresh_tick_or_none(s_ticks, SELL_CODE)
        if not isinstance(stk, dict):
            _log_native_tail_once(st, "WAIT_SELL_TICK", "[NATIVE_TAIL_D4B] 等待停泊仓 {0} 有效实时行情".format(SELL_CODE))
            return False
        s_last = _safe_pos_float(stk.get("lastPrice"), 0.0)
        s_open = _safe_pos_float(stk.get("open"), 0.0)
        s_pc = _safe_pos_float(SELL_PRE_CLOSE, 0.0) or _safe_pos_float(stk.get("lastClose"), 0.0)
        if s_last <= 0.0 or s_open <= 0.0 or s_pc <= 0.0:
            _log_native_tail_once(st, "WAIT_SELL_PX", "[NATIVE_TAIL_D4B] 停泊仓 {0} 行情异常(last={1:.2f}, open={2:.2f}, pre={3:.2f})".format(SELL_CODE, s_last, s_open, s_pc))
            return False
        s_dt = _resolve_eff_dt_floor(SELL_CODE, s_pc, stk)
        s_zt = _resolve_eff_zt_cap(SELL_CODE, SELL_ZT_PX, stk)
        s_has_bid = True
        if "bidVol" in stk:
            s_has_bid = _first_vol(stk.get("bidVol"), 0.0) > 0.0
        if _is_sealed_dt(stk, s_dt) or (s_dt > 0.0 and s_last <= s_dt + 0.005) or (not s_has_bid):
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: 停泊仓 {0} 封死跌停或买一量为0(last={1:.2f}, dt={2:.2f}, has_bid={3}), 放弃换仓!".format(SELL_CODE, s_last, s_dt, s_has_bid))
            return False
    else:
        emp_ok, emp_rsn = _is_broker_account_empty_safe()
        if not emp_ok:
            is_tr_emp = (
                emp_rsn in ("ACCOUNT_OFFLINE", "POS_QUERY_FAIL", "ORD_QUERY_FAIL", "POS_DIRTY_VOL")
                or emp_rsn.startswith("EXC:")
                or emp_rsn.startswith("HAS_ACTIVE_ORD:")
            )
            if is_tr_emp:
                _log_native_tail_once(st, "WAIT_EMP:" + emp_rsn, "[NATIVE_TAIL_D4B] 等待空仓柜台就绪({0}), 下秒重试".format(emp_rsn))
                return False
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: 账户非空({0}), 严禁双仓!".format(emp_rsn))
            return False
        has_bb, bb_rsn = _has_broker_morning_buy_safe()
        if has_bb:
            if bb_rsn in ("ORD_QUERY_FAIL", "DEAL_QUERY_FAIL") or bb_rsn.startswith("EXC:"):
                _log_native_tail_once(st, "WAIT_BB:" + bb_rsn, "[NATIVE_TAIL_D4B] 早盘买单核验瞬断({0}), 下秒重试".format(bb_rsn))
                return False
            st["native_tail_d4b_done"] = True
            _log("[NATIVE_TAIL_D4B] 拦截: 柜台已有早盘买入记录({0}), 严禁双仓!".format(bb_rsn))
            return False

    qcodes = [str(it[0]) for it in cands if isinstance(it, (list, tuple)) and len(it) == 3 and it[0]]
    ticks = _get_ticks_safe(ContextInfo, qcodes)
    turn_min = _safe_nonneg_float(TAIL_D4B_REAL_TURN_MIN, 40.0)
    hits = []
    eval_notes = []
    sell_c6 = _code6(SELL_CODE) if is_park_swap else ""
    for item in cands:
        if (not isinstance(item, (list, tuple))) or len(item) != 3:
            continue
        qcode = str(item[0] or "").strip()
        pre_c = _safe_pos_float(item[1], 0.0)
        rff_yi = _safe_pos_float(item[2], 0.0)
        if (not qcode) or pre_c <= 0.0 or rff_yi <= 0.0:
            eval_notes.append("{0}:SKIP(BAD_CFG)".format(qcode or "?"))
            continue
        if sell_c6 and _code6(qcode) == sell_c6:
            eval_notes.append("{0}:SKIP(SAME_AS_SELL)".format(qcode))
            continue
        tk = _get_fresh_tick_or_none(ticks, qcode)
        if not isinstance(tk, dict):
            eval_notes.append("{0}:SKIP(NO_TICK)".format(qcode))
            continue
        last_px = _safe_pos_float(tk.get("lastPrice"), 0.0)
        open_px = _safe_pos_float(tk.get("open"), 0.0)
        high_px = _safe_pos_float(tk.get("high"), 0.0) or last_px
        amt_raw = _safe_nonneg_float(tk.get("amount"), 0.0)
        if last_px <= 0.0 or open_px <= 0.0:
            eval_notes.append("{0}:SKIP(ZERO_PX)".format(qcode))
            continue
        now_pct = (last_px / pre_c - 1.0) * 100.0
        open_pct = (open_px / pre_c - 1.0) * 100.0
        high_pct = (high_px / pre_c - 1.0) * 100.0
        amt_yi = amt_raw / 1e8
        real_turn_pct = (amt_yi / rff_yi) * 100.0
        dt_px = _resolve_eff_dt_floor(qcode, pre_c, tk)
        zt_px = _resolve_eff_zt_cap(qcode, _calc_zt_px(qcode, pre_c), tk)
        rsns = []
        if not (-9.5 < now_pct < 0.0):
            rsns.append("now={0:+.2f}%!".format(now_pct))
        if dt_px > 0.0 and last_px <= dt_px + 0.005:
            rsns.append("AT_DT")
        if open_pct >= 5.0:
            rsns.append("open={0:+.2f}%>=5".format(open_pct))
        if high_pct >= 9.5:
            rsns.append("high={0:+.2f}%>=9.5".format(high_pct))
        if amt_raw <= 0.0:
            rsns.append("NO_AMT")
        elif real_turn_pct < turn_min:
            rsns.append("turn={0:.1f}%<{1:.1f}%".format(real_turn_pct, turn_min))
        if rsns:
            eval_notes.append("{0}:SKIP({1},now={2:+.2f}%,turn={3:.1f}%)".format(qcode, "/".join(rsns), now_pct, real_turn_pct))
        else:
            hits.append((real_turn_pct, qcode, _round2(last_px), _round2(zt_px), now_pct, open_pct, high_pct, amt_yi))
            eval_notes.append("{0}:PASS(now={1:+.2f}%,open={2:+.2f}%,high={3:+.2f}%,turn={4:.1f}%)".format(qcode, now_pct, open_pct, high_pct, real_turn_pct))

    if not hits:
        _log_native_tail_once(
            st,
            "SKIP|" + "|".join(eval_notes),
            "[NATIVE_TAIL_D4B] 暂未命中 ({0}) | {1}".format("换仓待命" if is_park_swap else "空仓待命", " ; ".join(eval_notes)),
        )
        return False

    hits.sort(key=lambda x: x[0], reverse=True)
    w_turn, w_code, w_last, w_zt, w_now_pct, w_open_pct, w_high_pct, w_amt_yi = hits[0]
    g = globals()
    g["BUY_MODE"] = "TAIL_DIRECT"
    g["BUY_STRATEGY"] = "s_duli_4b"
    g["BUY_CODE"] = w_code
    g["BUY_TRIGGER_PX"] = 0.0
    g["BUY_LIMIT_PX"] = w_zt
    g["BUY_OPEN_REF_PX"] = w_last
    g["BUY_OPEN_MAX_CHASE_PCT"] = 1.5
    g["BUY_OPEN_PRE_BURY"] = False
    g["BUY_SWAP_INCREMENTAL"] = bool(is_park_swap)
    g["BUY_BREAKOUT_CHASE_ONCE"] = False
    g["BUY_CANCEL_HHMM"] = 1500
    g["BUY_CASH_RATIO"] = 0.995
    g["BUY_MIN_CASH"] = 5000.0
    g["BUY_MAX_CASH"] = 0.0
    g["BUY_FIXED_SHARES"] = 0
    g["BUY_BASKET"] = []
    g["BUY_BASKET_REF"] = {}
    st["buy_single"] = _new_buy_slot()
    st["buy_basket"] = {}
    st["wait_cash_logged"] = False
    if is_park_swap:
        g["SELL_1455_MODE"] = "FORCE_1454_SWAP"
        g["SELL_PRE_CLOSE"] = _round2(s_pc)
        g["SELL_ZT_PX"] = _round2(s_zt)
        g["SELL_0925_CUT_BELOW"] = 0.0
        g["SELL_0925_TP_ABOVE"] = 0.0
        g["SELL_PRE_LIMIT_TP_PX"] = 0.0
        g["SELL_1030_VWAP_CUT"] = False
        g["SELL_1430_ZHA_BAN_RUN"] = False
        g["SELL_GUARD_START_HHMM"] = 0
        g["SELL_OPEN_DELAY_SEC"] = 0
        g["SELL_OPEN_UPTREND_MAX_SEC"] = 0
        g["SELL_OPEN_INIT_LEVEL"] = "bid2"
        g["SELL_CHASE_STEP_SEC"] = 6
        g["SELL_HARD_FLOOR_SEC"] = 12
        g["SELL_LINKED_BO_WARN_PCT"] = -1.0
        g["SELL_V232_3TO4_ENABLED"] = False
        g["SELL_V232_20CM_ENABLED"] = False
        g["SELL_V232_2TO3_ENABLED"] = False
        g["SELL_V232_DULI_20CM_ENABLED"] = False
        st["sell_single"] = _new_sell_slot()
        cur_av_sw = _get_avail_cash()
        st["init_avail_cash"] = cur_av_sw
        st["last_avail_cash"] = cur_av_sw
        st["init_prior_bought_amt"] = 0.0
        st["init_live_buy_commit"] = 0.0
        st["init_prior_sold_amt"] = 0.0
        st["swap_saw_old_pos"] = False
        st["swap_prior_sold_today"] = False
        st["swap_zero_streak"] = 0
        st["swap_cleared_ts"] = 0
        st["swap_old_est_proceeds"] = 0.0
        st["wait_swap_logged"] = False
        st["swap_cash_wait_logged"] = False
        st["swap_peak_pos"] = {}
        st["swap_base_sold_vol"] = {}
        st["swap_base_sold_amt"] = {}
        if not DRY_RUN:
            tot_s, can_s, pos_s_ok = _get_pos_volumes_safe(SELL_CODE)
            sv_s, sa_s, sv_s_ok = _get_sold_progress_safe(SELL_CODE)
            st["sell_single"]["base_sold_vol"] = sv_s if sv_s_ok else None
            st["swap_base_sold_vol"][SELL_CODE] = sv_s if sv_s_ok else None
            st["swap_base_sold_amt"][SELL_CODE] = sa_s if sv_s_ok else None
            if pos_s_ok and (tot_s > 0 or can_s > 0):
                st["sell_single"]["saw_pos"] = True
                st["sell_single"]["peak_pos"] = max(0, tot_s)
                st["swap_saw_old_pos"] = True
                st["swap_peak_pos"][SELL_CODE] = max(0, tot_s)
    st["native_tail_d4b_done"] = True
    _subscribe_realtime_quotes(ContextInfo, [w_code] + ([SELL_CODE] if is_park_swap else []))
    act_str = "FORCE_1454_SWAP({0}) + TAIL_DIRECT({1})".format(SELL_CODE, w_code) if is_park_swap else "TAIL_DIRECT({0})".format(w_code)
    _log("[NATIVE_TAIL_D4B] 触发! {0} | 命中={1} now={2:+.2f}% open={3:+.2f}% high={4:+.2f}% 额={5:.2f}亿 真换={6:.1f}%>=门槛{7:.1f}% ref={8:.2f} zt={9:.2f} | 全量={10}".format(
        act_str, w_code, w_now_pct, w_open_pct, w_high_pct, w_amt_yi, w_turn, turn_min, w_last, w_zt, " ; ".join(eval_notes)))
    return True


def init(ContextInfo):
    global _G_STATE
    try:
        ContextInfo.set_account(ACCOUNT_ID)
    except Exception as e:
        _log("WARN set_account: {0}".format(e))

    st = _new_global_state()
    _bind_ctx_state(ContextInfo, st)
    _G_STATE = st
    st["in_dispatch"] = True
    try:
        _v25_capture_manual_boot_cfg(st)
        ok_loaded = False
        if AUTO_JSON_ENABLED and (not st.get("auto_json_resolved")):
            ok_loaded = _try_load_auto_json(ContextInfo, st, from_init=True)
        if not ok_loaded:
            _apply_config_and_runtime_setup(ContextInfo, st, from_init=True)
        ContextInfo.run_time("on_timer", "1nSecond", "{0} 00:00:00".format(_today_str()))
    finally:
        st["in_dispatch"] = False


def handlebar(ContextInfo):
    pass
