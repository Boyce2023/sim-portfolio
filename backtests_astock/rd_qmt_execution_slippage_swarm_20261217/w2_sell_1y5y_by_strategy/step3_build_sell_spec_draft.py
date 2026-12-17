#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_build_sell_spec_draft.py — Assemble evidence-backed per-strategy sell spec draft CSV for QA."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent


def _pick_row(df: pd.DataFrame, scope: str, sid: str, sell_type: str = "ALL") -> dict:
    sub = df[(df["sample_scope"] == scope) & (df["strategy_id"] == sid) & (df["sell_type"] == sell_type) & (df["open_regime"] == "ALL")]
    return sub.iloc[0].to_dict() if not sub.empty else {}


def main() -> None:
    s1 = pd.read_csv(CUR / "w2_strategy_1m_summary.csv")
    s5 = pd.read_csv(CUR / "w2_strategy_5m_summary.csv")

    specs = [
        ("s_1to2", "常驻(5Y+1Y)", "破位斩仓/高开止盈", "分级处理: 弱/平开避第一秒砸盘(09:30:15后bid1/限价-0.3%阶梯), >=+5%极高开直接早跑", "STOP 5m N=24 零跌停, 首5m低-139.5bps后09:35拉回+93.5bps; >=+5%高开T+1 N=27全天续跌-260.7bps"),
        ("s_2to3", "常驻(5Y+1Y)", "极高开止盈/深水破位", "深水<-4%与>=+5%高开早跑(bid1追卖); 平开/弱低开[-4%,+1%)避09:30第一秒, 09:30:15后挂bid1/限价", "T+1 N=82: 弱/平开09:35拉回+83~+161bps且0~3.6%触跌停; 深水<-4% 28.6%触跌停; >=+5%高开09:40续跌-175.9bps"),
        ("s_3to4", "常驻(5Y+1Y)", "弱开破位斩仓/止盈", "强分化: 开盘<0%破位必须09:26预埋-1.2%或09:30:03抢跑; 开盘>=+1%避第一秒反弹再走", "STOP 5m N=22 09:35触跌停18.2%且收盘封死22.7%; TP N=3零跌停且09:35均值+182.1bps"),
        ("s_4to5", "常驻(5Y+1Y)", "弱开破位斩仓/高标兑现", "高位核按钮风险最大: 深水<-4%/弱开<0%坚决09:26预埋-1.5%至-1.8%保命出逃; 红开可09:30:10温柔卖", "STOP 5m N=9(小样本) 09:35触跌停33.3%且收盘22.2%; T+1深水N=4 75%触跌停, P5低至-1200.7bps"),
        ("s_high", "常驻(5Y+1Y)", "极高开止盈/弱开反包破位", "早跑为主(09:26预埋-0.5%至-1.0%或09:30:03 bid2): 高标尾盘封死跌停率高, 仅平开低吸不急砸-1.2%", "ACTUAL 5m N=8(小样本) P10首5m低-997.9bps且收盘跌停25.0%; TP N=7首5m低-535.9bps后09:40续跌-156.4bps"),
        ("s_fangong_legs", "常驻(5Y+1Y)", "让位清仓/次日早盘", "禁止-1.2%砸第一秒: 改09:30:15后温和限价(bid1/last)或联动BREAKOUT触发再卖", "T+1 N=54 零跌停(0.0%), 首5m低-117.8bps最小且09:35拉回+48.4bps, 仅38.9%跌破-1.2%"),
        ("s_20cm_l4_v11", "常驻(5Y+1Y)", "让位清仓", "严禁09:26预埋-1.2%砸第一秒! 改09:30:15后温和挂bid1/ask1(或联动BREAKOUT触发再卖)", "YIELD 5m N=8(小样本) 75%砸穿-1.2%但09:35均值+91.6bps/09:40 +171.9bps; T+1 N=102零跌停且09:40拉回+112.0bps"),
        ("s_20cm_l2_inst", "常驻(5Y+1Y)", "D0非板弱开M30斩仓/让位", "L2_M30低开<-3%按09:30:15温和限价出(禁砸-1.2%); 平红开让位严禁09:26预埋-1.2%", "STOP 5m N=15 零跌停且60%砸穿-1.2%后09:35拉回+77.8bps; YIELD N=7(小样本) 85.7%砸穿-1.2%; T+1 N=103零跌停"),
        ("s_20cm_l1_lowopen", "常驻(5Y+1Y)", "让位清仓/高开止盈", "平弱开让位禁砸-1.2%(09:30:15温和限价); 仅极高开>=+5%第一时间bid1兑现", "T+1 N=35 零跌停, 62.9%砸穿-1.2%但09:40拉回+120.1bps; 极高开TP(N=1)+8.63%开盘即砸-657.9bps"),
        ("s_abn12", "常驻(5Y; >=1.3T 2025+)", "让位清仓(PlanA)/DEV破位", "分两档: 弱开<-1%控异动需早跑(11%~40%触跌停); 平红开>=-1%让位改09:30:15温和限价或BREAKOUT联动换仓", "T+1 N=59 整体09:35触跌停11.9%, 但全集中在深水<-4%(40%)与弱低开(11.1%); 红开>=+1%零跌停且09:35 +186.3bps"),
        ("s_5ban", "暂态(仅2026-07+)", "DEV95/破位/止盈", "早盘偏弱易续跌, 宜09:30:03至09:30:10主动按bid1/bid2阶梯走, 弱低开<-1%可预埋-1.0%至-1.2%", "ACTUAL 5m N=13(小样本)/1m N=10(小样本): 1m 09:31至09:40均值为负(-79/-119/-59bps); T+1 N=17触跌停17.6%"),
        ("s_duli_20cm", "暂态(仅2026-07+)", "D1弱开斩仓", "禁止砸第一秒! 09:30:15后温和限价卖出", "T+1 5m N=9(小样本): 零跌停, 09:35拉回+71.5bps; ACTUAL N=1开盘-4.68%后09:35飙+494.4bps"),
        ("s_duli_4b", "暂态(仅2026-10+)", "13:45未封板清仓(偶发让位)", "样本极小(N=5); 常规13:45盘中走bid1/bid2阶梯, 若早盘让位暂依控异动弱开早跑/平开温和原则", "T+1 5m N=5(极小样本): 零跌停, 首5m低-280.4bps且09:35维持-105.9bps, 80%砸穿-1.2%"),
        ("s_duli_kayidong", "暂态(仅2026-10+)", "ABN95开盘止盈/弱开-5%斩仓", "样本极小(N=3); 开盘高开>=+4%触ABN95止盈可09:30:03挂bid1不追砸-1.2%; 弱开<-5%按破位早跑", "ACTUAL 1m/5m N=1(极小样本, 电科网安+4.70%开盘): 09:31低-563.3bps后09:35拉回497.4bps至-93.9bps"),
    ]

    rows = []
    for sid, win, role, rec_rule, ev_note in specs:
        a5 = _pick_row(s5, "ACTUAL_OPEN_SELL", sid, "ALL")
        h5 = _pick_row(s5, "HELD_T1_MORNING", sid, "ALL")
        a1 = _pick_row(s1, "ACTUAL_OPEN_SELL", sid, "ALL")
        h1 = _pick_row(s1, "HELD_T1_MORNING", sid, "ALL")
        rows.append({
            "strategy_id": sid,
            "window_scope": win,
            "open_sell_scenarios": role,
            "actual_5m_n": a5.get("n", 0),
            "actual_5m_0935_low_bps": a5.get("m5_0935_low_bps_mean"),
            "actual_5m_0935_close_bps": a5.get("m5_0935_close_bps_mean"),
            "actual_5m_0940_close_bps": a5.get("m5_0940_close_bps_mean"),
            "actual_5m_below_m120_pct": a5.get("m5_0935_below_m120_pct"),
            "actual_5m_close_dt_pct": a5.get("m5_close_dt_pct"),
            "t1_5m_n": h5.get("n", 0),
            "t1_5m_0935_low_bps": h5.get("m5_0935_low_bps_mean"),
            "t1_5m_0935_close_bps": h5.get("m5_0935_close_bps_mean"),
            "t1_5m_0940_close_bps": h5.get("m5_0940_close_bps_mean"),
            "t1_5m_touch_dt_pct": h5.get("m5_0935_touch_dt_pct"),
            "t1_5m_below_m120_pct": h5.get("m5_0935_below_m120_pct"),
            "actual_1m_n": a1.get("n", 0),
            "actual_1m_0931_low_bps": a1.get("m1_0931_low_bps_mean"),
            "actual_1m_0935_close_bps": a1.get("m1_0935_close_bps_mean"),
            "t1_1m_n": h1.get("n", 0),
            "t1_1m_0931_low_bps": h1.get("m1_0931_low_bps_mean"),
            "t1_1m_0935_close_bps": h1.get("m1_0935_close_bps_mean"),
            "recommended_sell_rule": rec_rule,
            "empirical_evidence_note": ev_note,
        })

    out = pd.DataFrame(rows)
    out.to_csv(CUR / "w2_per_strategy_sell_spec_draft.csv", index=False)
    print(f"Saved w2_per_strategy_sell_spec_draft.csv ({len(out)} strategies)")


if __name__ == "__main__":
    main()
