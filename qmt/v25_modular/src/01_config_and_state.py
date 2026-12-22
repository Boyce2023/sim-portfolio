# -*- coding: utf-8 -*-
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
# === MODULE_HEADER_END ===

import math

# ==================== 每日参数区 (S4.0 V25.4 路线1纯剪贴板直贴模式; AUTO_JSON_ENABLED=False) ====================
_PARAM_BLOCK_START_GUARD = "V254_START"  # 剪贴板首行哨兵(严禁漏贴, 启动0.1秒校验防NameError)
DRY_RUN = False                   # 实盘真单已由Buwen于2026-12-04显式授权开启; 改True可切回演练
AUTO_JSON_ENABLED = False         # 路线1总闸: False=纯剪贴板直贴参数块模式(大QMT全盘零读文件); True=读本地JSON
AUTO_JSON_PATH = r"C:\qmt_state\daily_order_signal.json"  # 本机同步路径(严禁直接读UNC防QMT Forbidden fileIO)
AUTO_JSON_MANUAL_OVERRIDE = False # True=强制手工优先; False下若顶部填了BUY_CODE/SELL_CODE仍以手工优先
ACCOUNT_ID = "18890995"           # 中金财富普通股票资金账号 (勿填客户号 23270291)
TRADE_DATE = "2026-12-04"         # 当日交易日锁 (AUTO_JSON成功加载后自动刷新为当日YYYY-MM-DD)

# --- [模块 A] 买入任务 (不买则 BUY_MODE = "NONE") ---
BUY_MODE = "NONE"                 # "NONE" | "OPEN_DIRECT"(直买) | "BREAKOUT"(盘中突破) | "BASKET"(反攻篮子)
BUY_STRATEGY = "s_2to3"           # s_1to2|s_2to3|s_3to4|s_4to5|s_high|s_20cm|s_20cm_deepopen|s_5ban|s_duli_20cm|s_fangong|s_duli_4b|s_duli_kayidong (s_pry已退役)
BUY_CODE = ""                     # 单票代码加后缀, 如 "002651.SZ" / "688592.SH"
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
SELL_CODE = ""                    # 单票在持代码加后缀, 如 "600722.SH"
SELL_STRATEGY = "s_2to3"          # s_1to2|s_2to3|s_3to4|s_4to5|s_high|s_20cm|s_20cm_deepopen|s_5ban|s_duli_20cm|s_fangong|s_duli_4b|s_duli_kayidong|s_pry(仅兼容卖出)
SELL_PRE_CLOSE = 0.0              # 昨日收盘价
SELL_ZT_PX = 0.0                  # 今日涨停价 (0且昨收>0时自动按板块10%/20%精准四舍五入推导, 保护一字板)
SELL_0925_CUT_BELOW = 0.0         # 早盘低开破位斩仓线: open<=此价早盘清仓 (0=关, 9999=开盘必清)
SELL_0925_TP_ABOVE = 0.0          # 早盘极高开止盈线: open>=此价且非一字早盘直接止盈 (0=关)
SELL_PRE_LIMIT_TP_PX = 0.0        # 盘前预挂固定限价止盈价 (高开越过此线且未封板立即按笼子底格兑现)
SELL_1030_VWAP_CUT = False        # 一进二专属: 10:30:00-10:30:20单次快照, 未封板且last<VWAP弱斩
SELL_1430_ZHA_BAN_RUN = False     # 一进二专属: 10:30封死涨停, 14:30后炸板抢跑
SELL_1430_REQUIRE_1030_ZT = True  # True=严格校验10:30已封死; False=晚于10:30启动时按high>=zt兼容判定
SELL_GUARD_START_HHMM = 1345      # 护利监控生效时间 (1345; 填0关闭护利监控)
SELL_GUARD_ACTIVATE_PCT = 8.5     # 护利激活线: 日内最高涨幅>=+8.5%
SELL_GUARD_FLOOR_PCT = 6.5        # 护利回落线: 二进三=6.5, 四进五高风=6.5/低风=5.0, 三进四V23.2高风=8.0/低风=6.5
SELL_1455_MODE = "CLOSE_NOT_ZT"   # "NONE" | "CLOSE_NOT_ZT" | "KEEP_TRUE_YANG" | "DROP_1_5" | "CLOSE_1345_NOT_ZT" | "CLOSE_FORCE" | "FORCE_1454_SWAP"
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
SELL_V232_3TO4_ENABLED = True     # 总开关(s_3to4专属): risk7>=1剥离首阴豁免 + >=10:00二次炸板破均价 + 13:45护利+6.5%/+8.0%
SELL_3TO4_RISK7_CNT = 0           # s_3to4 7项风险因子命中数 (0=低风险底线+6.5%保留首阴豁免; >=1=底线+8.0%并剥离14:55首阴豁免)
SELL_3TO4_REOPEN_START_HHMM = 1000  # s_3to4 二次炸板破均价监控起始时间
SELL_3TO4_REOPEN_CNT_MIN = 2      # s_3to4 最小开板次数 (>=2 且 last<VWAP 卖出)

SELL_V232_20CM_ENABLED = True     # 总开关(s_20cm/s_20cm_deepopen专属): >=13:15峰值>=+8%回撤>=3.5pp且破均价锁盈(限价止盈优先)
SELL_20CM_TRAIL_START_HHMM = 1315 # s_20cm 午后动态锁盈起始时间
SELL_20CM_TRAIL_ARM_PCT = 8.0     # s_20cm 日内相对昨收最高涨幅激活门槛 (%)
SELL_20CM_TRAIL_DD_PP = 3.5       # s_20cm 自日内最高涨幅回撤百分点门槛 (pp)

SELL_V232_2TO3_ENABLED = True     # 总开关(s_2to3专属): D3不涨停>=10:30连破4根5m均价 + 全体>=13:30连破3根5m均价且<=-2%
SELL_2TO3_BUY_DAY_SEALED = True   # s_2to3 买入日(D3)是否封死涨停 (False=次日不涨停触发10:30连破4根5m均价先撤; True=封板连板期)
SELL_2TO3_HOLD_DAY = 1            # s_2to3 持仓天数 (买入次日=1; 仅 hold_day==1 且不涨停走10:30连破4根5m均价)
SELL_2TO3_UNSEAL_HHMM = 1030      # s_2to3 未涨停股破均价监控起始时间
SELL_2TO3_UNSEAL_BARS = 4         # s_2to3 未涨停股连续5m破均价根数 (>=4)
SELL_2TO3_PM_HHMM = 1330          # s_2to3 全体持仓午后走弱监控起始时间
SELL_2TO3_PM_BARS = 3             # s_2to3 全体持仓连续5m破均价根数 (>=3)
SELL_2TO3_PM_MAX_PCT = -2.0       # s_2to3 全体持仓午后走弱实时涨幅上限 (%)

# --- [模块 D] V25.5 早盘直贴原生尾盘独立四板条件单 (AUTO_JSON_ENABLED=False 也生效) ---
TAIL_D4B_CANDS = []               # 09:25预填洁净4板 [(qcode, prev_close, real_free_mcap_yi), ...]; 非ON则空
TAIL_D4B_REAL_TURN_MIN = 40.0     # 14:54真实自由流通换手率下限% (amount/1e8/real_free_mcap_yi*100)
TAIL_D4B_PARK_SWAP = False        # True=仅当在持SELL_CODE为合规停泊仓时启用14:54 FORCE_1454_SWAP换入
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
