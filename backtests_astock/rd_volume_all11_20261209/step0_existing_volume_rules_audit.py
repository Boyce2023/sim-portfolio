#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_existing_volume_rules_audit.py — Exact audit of existing volume/turnover/amount rules in S4.3 + duli_4b."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent

ROWS = [
    ("s_1to2", "一进二V20", "amt_yi(点值); turn_pct(硬门<=20%+加减分); amt_5d_ratio_ex(加减分+tightness)", "real_turn; amt_ratio_20d; amt_ratio_1d", "硬门turn<=20%,18<=mcap<=220; 额2.2~15亿+18/<1.8亿-25/>15亿-10; 5日量比<=1.75+15/>2.3-15/>4紧度-15"),
    ("s_2to3", "二进三V23.2+C2", "real_turn(p4_4配锁仓); tie_amt_bps", "amt_yi硬门/分档; turn_pct; amt_ratio_20d; amt_ratio_5d; amt_ratio_1d", "p4_4: real_turn<15%-8; lock>=50%且25~65%+8, 15~25%+5; 仅同日tie_amt_bps破平"),
    ("s_3to4", "三进四V23.2", "turn_pct(评分带); 盘中风控amt>5d*3.5(仅出场)", "入场amt_yi; 入场real_turn; 入场amt_ratio_20d/5d/1d", "入场T17出8.5~31%-10, T08在9.5~28%+3; 出场7风险因子#3昨额>5日均3.5倍收紧护利"),
    ("s_4to5", "四进五RD048", "to_ratio_d4_d3(四板/三板换手比); real_free_mcap(F49)", "amt_yi; real_turn; turn_pct; amt_ratio_20d; amt_ratio_5d", "left_gene: 0.70<=to_ratio_d4_d3<=1.35且均开板+3; F49看lock>=50%且12<=rfm<=35亿"),
    ("s_high", "高标首阴V5.1", "turn_pct(硬门<=35%); real_free_mcap>=45亿", "amt_yi; real_turn; amt_ratio_20d; amt_ratio_5d; amt_ratio_1d(首阴放缩量)", "硬门D1表观换手<=35%; F1锁仓>=45%或真流>=45亿+6/-6; 无金额与量比规则"),
    ("s_fangong", "反攻V23.1", "amt20_yi(硬门>=2亿); amt_ratio20_t0(评分+破平)", "T0当日amt_yi; real_turn; turn_pct; amt_ratio_5d; amt_ratio_1d", "硬门20日均额>=2.0亿; p2评分1.2<=amt_ratio20<=4.5+2, <0.8-1; tie取clip(ratio20,0,10)"),
    ("s_20cm_l4_v11", "20cm深水V1.1", "amt_yi(硬门>=1亿); real_free_mcap<=20亿(+4); tie_amt_bps", "更高amt_yi分档; real_turn; turn_pct; amt_ratio_20d/5d/1d", "硬门昨额>=1.0亿; 真流<=20亿+4; 同日tie_amt_bps破平"),
    ("s_20cm_l2_inst", "20cm早盘真公募", "板块内amt_yi排名; real_free_mcap分位; tie_amt_bps", "amt_yi硬门/分档; real_turn; turn_pct; amt_ratio_20d/5d/1d", "无绝对成交额硬门(有机构净买>=0.8亿); 板块内amt_yi第1/2名加分; 同日tie_amt_bps"),
    ("s_20cm_l1_lowopen", "20cm早盘低开", "amt_yi(硬门>=1亿); amt20_bps(分支B); tie_amt_bps", "real_turn; turn_pct; amt_ratio_20d/5d/1d", "硬门昨额>=1.0亿; 分支B对amt20占市场bps分段打分; 同日tie_amt_bps"),
    ("s_5ban", "独立五板(零梯队)", "仅同日amt_yi排序(播报提示真换手>=15%不否决)", "amt_yi硬门; real_turn; turn_pct; amt_ratio_20d/5d/1d", "仅同日多只时按sig_date amt_yi降序取第1; 实盘播报仅提示锁仓与真换手"),
    ("s_duli_20cm", "独立20cm(零梯队)", "amt_yi(硬门>=5亿); tie_amt_bps", "更高amt_yi分档; real_turn; turn_pct; amt_ratio_20d/5d/1d", "硬门信号日amt_yi>=5.0亿; 无换手率与量比规则"),
    ("duli_4b", "独立四板V1.1(尾盘)", "real_turn(硬门>=40%+降序第1)", "amt_yi; turn_pct对比; amt_ratio_20d/5d; amt_ratio_1d(断板/4板比)", "14:55当日成交额/真实自由流通市值>=40.0%并按真换手降序取第1"),
]

df = pd.DataFrame(ROWS, columns=["strategy", "cn_name", "already_used", "not_used", "exact_code_details"])
df.to_csv(OUT_DIR / "existing_volume_rules_audit.csv", index=False)
print(f"Saved existing_volume_rules_audit.csv ({len(df)} rows)")
