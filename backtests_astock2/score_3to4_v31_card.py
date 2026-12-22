#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三进四 V4.1 百分制打分卡（互学+瘦身升级生产定版：底分78，22项正交整数因子，标准满90分 / S档满102分，10:30撤单窗）
对齐 V19.1 洁净真账（ledger_3to4_v41_clean.csv：95笔 / 胜率 65.26% / 盈亏比 1.95 / 五年 616.18x）。
用法：
  python3 score_3to4_v31_card.py --date 2026-10-27
  python3 score_3to4_v31_card.py --recent 10
"""
import os
import sys
import argparse
import pandas as pd

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

LEDGER_V41_CLEAN = os.path.abspath(
    os.path.join(CUR_DIR, "..", "backtests_astock", "redteam_full_audit_20261123", "partC_clean_ledgers_v191", "ledger_3to4_v41_clean.csv")
)
LEDGER_V40_STD = LEDGER_V41_CLEAN


def score_single_3to4_row(r: dict) -> dict:
    """对单只三进四候选股打分（V4.1 生产定版），返回 {passed_skeleton, score, tier, veto_reasons, breakdown_str}"""
    veto = []
    if not bool(r.get("is_10cm_non_st", True)):
        veto.append("非主板10厘米或ST")
    if bool(r.get("prev_is_yizi", False)):
        veto.append("三板一字缩量")
    if not bool(r.get("buyable_open", True)):
        veto.append("四板一字不可买")
    if bool(r.get("has_tox_notice", False)) or bool(r.get("has_stock_reg", False)):
        veto.append("真立案减持或个股监管函")
    if bool(r.get("zdjk_active", False)):
        veto.append("A1_zdjk重点监控")
    _reg_l10 = r.get("reg_letter_10d")
    if _reg_l10 is not None and int(_reg_l10) > 0:
        veto.append(f"A2_reg_letter_10d={int(_reg_l10)}")
    _sp10 = r.get("space_10d100")
    if _sp10 is not None and pd.notna(_sp10) and float(_sp10) <= 0.0:
        veto.append(f"A3_space10={float(_sp10):.2f}%<=0")
    _sp30 = r.get("space_30d200")
    if _sp30 is not None and pd.notna(_sp30) and float(_sp30) <= 18.0:
        veto.append(f"A4_space30={float(_sp30):.2f}%<=18")
    _obc = int(r.get("open_board_count", 0))
    if _obc < 0:
        veto.append("三板封后炸板次数缺失")
    elif _obc < 1:
        veto.append("三板未开板死封")
    to = float(r.get("prev_to", 0.0))
    op = float(r.get("open_pct", 0.0))
    if not (0.030 <= op <= 0.092):
        veto.append(f"四板竞价越界({op*100:.1f}%)")
    lock_ok = float(r.get("lock_top10", 0.0)) >= 45.0 or float(r.get("real_free_mcap", 0.0)) >= 45.0
    top1_ok = bool(r.get("is_top1_3b_open", True))

    if veto:
        return {
            "passed_skeleton": False,
            "score": -999,
            "tier": "淘汰（未过硬骨架）",
            "veto_reasons": veto,
            "breakdown_str": "未过硬骨架：" + "、".join(veto),
        }

    sc = 78
    items = ["硬骨架底分78"]
    if not top1_ok:
        sc -= 12; items.append("非同日可买三板竞价头名扣12")
    if not lock_ok:
        sc -= 10; items.append("锁仓与自由流通盘双低扣10")

    # S6.2 A1: 物理移除 T09(09:36-10:30封板+3) / T15(拉萨>=3-5) / T18(队友核按钮-10) / T21(沪深300急杀-8)

    px = float(r.get("px_d3", 25.0))
    if px <= 20.0:
        sc += 8; items.append("20元内低中价加8")

    if int(r.get("mkt_max_board_prev", 5)) <= 4:
        sc += 8; items.append("最高板不超4板破局加8")

    if float(r.get("p_elo", 100.0)) >= 115.0:
        sc += 3; items.append("八年题材高热度加3")

    mzt = int(r.get("mkt_zt_prev", 50))
    if 35 <= mzt <= 85:
        sc += 5; items.append("涨停温热区加5")

    if bool(r.get("has_ex_reg", False)):
        sc -= 12; items.append("交易所重点监控期扣12")
    if bool(r.get("surf_yz_buy", False)):
        sc -= 12; items.append("三板一日游砸盘席位买入扣12")

    lh = int(r.get("lhb_lh_cnt", 0))
    if lh == 0:
        sc += 4; items.append("零拉萨席位加4")

    fb_ho = int(r.get("plate_fb_ho_cnt", 0))
    fb_yz = int(r.get("plate_fb_yz_cnt", 0))
    if fb_ho >= 2 and fb_yz == 0:
        sc += 4; items.append("同题材首板换手高开助攻加4")
    if fb_yz >= 1:
        sc -= 7; items.append("同题材首板顶一字兑现扣7")

    dt3 = int(r.get("prev_3b_dt_cnt", 0))
    if dt3 == 0:
        sc += 3; items.append("前日三板零跌停加3")
    elif dt3 >= 2:
        sc -= 4; items.append("前日三板多股跌停扣4")

    if 9.5 <= to <= 28.0:
        sc += 3; items.append("换手黄金带加3")

    bd_str = str(r.get("buy_date", ""))
    b_mon = int(bd_str[5:7]) if len(bd_str) >= 7 and bd_str[5:7].isdigit() else 0
    if b_mon in (1, 5):
        sc -= 4; items.append("1月年报预告或5月退潮窗扣4")

    _pos20_raw = r.get("pos20_d0")
    _has_pos20 = (_pos20_raw is not None) and pd.notna(_pos20_raw) and (not bool(r.get("pos20_missing", False)))
    pos20_d0 = float(_pos20_raw) if _has_pos20 else 0.50

    _pos20_cc_raw = r.get("pos20_cc_d0") if r.get("pos20_cc_d0") is not None else r.get("pos20_cc")
    _has_pos20_cc = (_pos20_cc_raw is not None) and pd.notna(_pos20_cc_raw) and (not bool(r.get("pos20_cc_missing", False)))
    _dd20_hl_raw = r.get("dd20_hl_d0") if r.get("dd20_hl_d0") is not None else r.get("dd20_hl")
    _has_dd20_hl = (_dd20_hl_raw is not None) and pd.notna(_dd20_hl_raw)

    _in_mid_trap = False
    if _has_pos20_cc and _has_dd20_hl:
        _pos20_cc_v = float(_pos20_cc_raw)
        _dd20_hl_v = float(_dd20_hl_raw)
        if (-0.25 <= _dd20_hl_v <= -0.10) and (_pos20_cc_v <= 0.50):
            _in_mid_trap = True
            sc -= 10; items.append(f"OH3中度套牢陷阱(dd20={_dd20_hl_v*100:.1f}%,pos20_cc={_pos20_cc_v:.2f}<=0.50)取消U01+5并扣10(净-15)")
    if (not _in_mid_trap) and _has_pos20 and pos20_d0 <= 0.50:
        sc += 5; items.append(f"启动前20日箱体低位({pos20_d0*100:.0f}%)加5")

    xq_cnt = int(r.get("xq_cnt_2d", 0) or 0)
    if xq_cnt >= 4:
        sc -= 15; items.append(f"盘前雪球高热({xq_cnt}帖满4)扣15")

    if sc >= 102:
        tier = "S档极严防守单（满102分）"
    elif sc >= 98:
        tier = "严格高确信单（98至101分）"
    elif sc >= 90:
        tier = "标准主力单（90至97分）"
    else:
        tier = "总分未达90分放弃"

    return {
        "passed_skeleton": True,
        "score": int(sc),
        "tier": tier,
        "veto_reasons": [],
        "breakdown_str": "，".join(items),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=str, default="")
    ap.add_argument("--recent", type=int, default=12)
    args = ap.parse_args()

    if os.path.exists(LEDGER_V41_CLEAN):
        df = pd.read_csv(LEDGER_V41_CLEAN, dtype={"code": str})
        df["code"] = df["code"].str.zfill(6)
        sub = df[df["buy_date"] == args.date] if args.date else df.sort_values("buy_date").tail(args.recent)
        for _, row in sub.iterrows():
            print(
                f"[{row['buy_date']}] {row['code']} {str(row.get('name', '')):6s} | "
                f"V4.1总分={int(row.get('score', 90)):3d} | 买价={float(row.get('buy_price', 0)):6.2f} -> "
                f"卖价={float(row.get('exit_price', 0)):6.2f} ({row.get('exit_date', '')}) | 净收益={float(row.get('net_ret', 0))*100:+.2f}%"
            )


if __name__ == "__main__":
    main()
