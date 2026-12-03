#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_scorecard_500vec.py — Single Source of Truth for E2_500VEC Orthogonal Cross-Strategy Scorecard.
Combines:
  - Classic Wave-2 Shrunk Restart micro-physics (`W2_14F_Pro`, 14 pillars)
  - Orthogonal 18-pillar Cross-Strategy Vector Scorecard (`W2_VEC18_ORTHO`, max |Spearman r| = 0.483 <= 0.55),
    integrating: Top10 lockup real turnover (`cs_real_turn`), V3.3 SW2 washout (`v33_sw2_dd120`) & ETF ignition
    (`v33_etf22_amt_spike`), Margin overhang (`d6_rzyezb_pct`), Battle-tested dragon opens (`d1_pk_tot_open_cnt`,
    `d1_wave_len_days`), Flash/IR sector heat z-score (`alt_fh_heat_20d_z`), 3to4 institutional flush
    (`cs_3to4_org_sell_2kw`), RD035 break-board fear (`rd35_l1_duanban_damian`), RD050 ETF tailwind
    (`rd50_prim_etf_ret1`), Wake-up elasticity (`d2_amp_ratio`), CLV bell `[0.65, 0.92)`, and 4 hard traps
    (`v33_clx_mine`, `alt_xq_crowd_trap`, `cs_4to5_quant_sell`, `d7_earn_pre_neg_90d`).
Unified Score: `sc_500vec = 0.5 * W2_14F_Pro + 0.5 * W2_VEC18_ORTHO` (strictly locked in IS <= 2023-12-31).
Zero yfinance (D12).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro


VEC18_SPEC = [
    ("P1 [D13/2to3]", "cs_real_turn", "扣前十大流通股东锁仓真实换手率收缩", "<7.5%: +14 | <11.5%: +9 | <16%: +4 | >=25%: -15"),
    ("P2 [D11/V3.3]", "v33_sw2_dd120", "申万二级120日回撤板块真出清", "<=-10%: +3 | >-2%: -2"),
    ("P3 [D2]", "d2_vol_ratio_pk", "买日成交量相对波峰缩量钟形甜区", "0.14..0.36: +9 | <0.14或<0.48: +4 | >=0.70: -10"),
    ("P4 [D5]", "d5_min_hr10_wave + d5_hr10_t", "一波逼近异动且调整期充分释放空间", "min<=0.20&hr>=0.28: +9 | <=0.32&>=0.18: +5 | >0.50: -9"),
    ("P5 [D2]", "d2_dist_ma20", "收盘偏离20日均线冷却度", "<=8%: +4 | <=16%: +2 | >=26%: -9"),
    ("P6 [D2]", "d2_ret1_t + d2_clv_t", "二波重启企稳推力与CLV钟形甜区(避开>=0.92透支)", "0.5%<=r1<6.5%&0.65<=clv<0.92: +7 | r1>=0&clv>=0.5: +3 | r1<-1.5%: -7"),
    ("P7 [D2]", "d2_amp_ratio", "买日振幅较调整期唤醒弹性(纠正低振幅假死)", ">=0.85: +5 | >=0.68: +2 | <0.52: -5"),
    ("P8 [D2]", "d2_pull_lsh_mean", "调整期日均下影线承接吸收度", ">=0.33: +5 | <0.16: -4"),
    ("P9 [D1]", "d1_pk_tot_open_cnt + d1_wave_len_days", "一波分歧换手开板龙与波段记忆长度", "open>=2:+6/==1:+3/0:-4 ; wlen>=15:+2/<11:-3"),
    ("P10 [D11/V3.3]", "v33_etf22_amt_spike", "V3.3行业ETF成交额点火脉冲", ">=1.12: +6 | >=0.98: +3 | <0.80: -5"),
    ("P11 [D6]", "d6_rzyezb_pct", "融资余额占流通市值拥挤负向排雷(纠正F8误区)", ">=5.5%: -7 | >=3.5%: -3 | (0,2.5%): +4"),
    ("P12 [D15/Alt]", "alt_fh_heat_20d_z", "行业快讯互动易20日截面Z低热潜伏(反过热)", "<=-0.15: +4 | >=0.80: -5"),
    ("P13 [D4]", "d4_sw2_ex5_t", "申万二级5日超额防追高过热", "<2%: +4 | >=4.5%: -6"),
    ("P14 [D3/3to4]", "d3_lhasa_max_eod + cs_3to4_org_sell_2kw", "去拉萨接盘与T-1机构已出清", "lhm>=0.25:-12/lhd>0&<0.10:+3 ; org_sell>=1:+4"),
    ("P15 [D8/RD035]", "d8_mkt_zhaban + zb3 + rd35_duanban_damian", "全市场3日低炸板顺风与RD035断板大面出清", "zb<=26%&zb3<=30%&mew>=-0.3%:+5 | >=36%或34%:-8 ; damian<4.5%:-4/>=16%:+2"),
    ("P16 [D8/RD050]", "d8_mkt_amt_vs_20d + rd50_prim_etf_ret1", "全市场放量与RD050对应ETF正动量共振", "amt>=1.0或etf>=0.8%:+3 | amt<0.82&etf<-0.5%:-4"),
    ("P17 [D6/D1]", "d6_free_float_ratio + is_20", "真实自由流通比与10cm主板结构", "ff>=0.88:+2/<0.70:-3 ; 10cm:+4/20cm:-6"),
    ("P18 [D7/D11/D15]", "clx_mine + xq_trap + quant_sell + earn_neg", "四类高危硬排雷(高位巨量阴/雪球拥挤/量化砸盘/预亏)", "预亏:-8 | CLX:-10 | 雪球拥挤:-10 | 量化净卖:-4"),
]


def compute_w2_vec18_ortho(
    df: pd.DataFrame,
    perturb: dict[str, float] | None = None,
    drop_pillar: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    p = perturb or {}
    m_rturn = p.get("rturn", 1.0)
    m_vpk = p.get("vpk", 1.0)
    m_hr = p.get("hr10", 1.0)
    m_ma20 = p.get("ma20", 1.0)
    m_zb = p.get("zb", 1.0)
    m_lsh = p.get("lsh", 1.0)
    m_etf = p.get("etf", 1.0)
    m_ampr = p.get("ampr", 1.0)
    m_rz = p.get("rz", 1.0)

    def ga(c: str, default: float = np.nan) -> np.ndarray:
        if c not in df.columns:
            return np.full(len(df), default, dtype=float)
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)

    rturn = ga("cs_real_turn", 12.0)
    sw2dd = np.nan_to_num(ga("v33_sw2_dd120", 0.0), nan=0.0)
    vpk = ga("d2_vol_ratio_pk", 0.5)
    min_h10 = ga("d5_min_hr10_wave", 0.5)
    h10 = ga("d5_hr10_t", 0.0)
    dma20 = ga("d2_dist_ma20", 0.15)
    r1 = ga("d2_ret1_t", 0.0)
    clv = ga("d2_clv_t", 0.5)
    ampr = ga("d2_amp_ratio", 0.7)
    lsh_p = ga("d2_pull_lsh_mean", 0.2)
    pk_open = ga("d1_pk_tot_open_cnt", 0.0)
    wlen = ga("d1_wave_len_days", 14.0)
    etf_spk = ga("v33_etf22_amt_spike", 1.0)
    rzyezb = ga("d6_rzyezb_pct", 0.0)
    fh_z = ga("alt_fh_heat_20d_z", 0.0)
    sw2ex = np.nan_to_num(ga("d4_sw2_ex5_t", 0.0), nan=0.0)
    lhd = np.nan_to_num(ga("d3_lhb_days_eod", 0.0), nan=0.0)
    lhm = np.nan_to_num(ga("d3_lhasa_max_eod", 0.0), nan=0.0)
    org_sell = np.nan_to_num(ga("cs_3to4_org_sell_2kw", 0.0), nan=0.0)
    zb = ga("d8_mkt_zhaban_rate_t", 0.3)
    zb3 = ga("d8_mkt_zb_3d_avg", 0.3)
    mew = ga("d8_mkt_ew_ret_t", 0.0)
    damian = ga("rd35_l1_duanban_damian", 15.0)
    mkt_amt = ga("d8_mkt_amt_vs_20d", 1.0)
    etf_r1 = np.nan_to_num(ga("rd50_prim_etf_ret1", 0.0), nan=0.0)
    ff = ga("d6_free_float_ratio", 0.9)
    is20 = ga("is_20", 0.0)
    epneg = np.nan_to_num(ga("d7_earn_pre_neg_90d", 0.0), nan=0.0)
    clx = np.nan_to_num(ga("v33_clx_mine", 0.0), nan=0.0)
    xqt = np.nan_to_num(ga("alt_xq_crowd_trap", 0.0), nan=0.0)
    qsell = np.nan_to_num(ga("cs_4to5_quant_sell", 0.0), nan=0.0)

    p1 = np.where(np.isfinite(rturn) & (rturn < 7.5 * m_rturn), 14.0, np.where(np.isfinite(rturn) & (rturn < 11.5 * m_rturn), 9.0, np.where(np.isfinite(rturn) & (rturn < 16.0 * m_rturn), 4.0, np.where(rturn >= 25.0 * m_rturn, -15.0, 0.0))))
    p2 = np.where(sw2dd <= -0.10, 3.0, np.where(sw2dd > -0.02, -2.0, 0.0))
    p3 = np.where((vpk >= 0.14) & (vpk < 0.36 * m_vpk), 9.0, np.where(vpk < 0.48 * m_vpk, 4.0, np.where(vpk >= 0.70 * m_vpk, -10.0, 0.0)))
    p4 = np.where((min_h10 <= 0.20) & (h10 >= 0.28 * m_hr), 9.0, np.where((min_h10 <= 0.32) & (h10 >= 0.18 * m_hr), 5.0, np.where(min_h10 > 0.50, -9.0, 0.0)))
    p5 = np.where(dma20 <= 0.08 * m_ma20, 4.0, np.where(dma20 <= 0.16 * m_ma20, 2.0, np.where(dma20 >= 0.26 * m_ma20, -9.0, 0.0)))
    p6 = np.where((r1 >= 0.005) & (r1 < 0.065) & (clv >= 0.65) & (clv < 0.92), 7.0, np.where((r1 >= 0.0) & (clv >= 0.50), 3.0, np.where(r1 < -0.015, -7.0, 0.0)))
    p7 = np.where(ampr >= 0.85 * m_ampr, 5.0, np.where(ampr >= 0.68 * m_ampr, 2.0, np.where(ampr < 0.52 * m_ampr, -5.0, 0.0)))
    p8 = np.where(lsh_p >= 0.33 * m_lsh, 5.0, np.where(lsh_p < 0.16 * m_lsh, -4.0, 0.0))
    p9 = np.where(pk_open >= 2.0, 6.0, np.where(pk_open >= 1.0, 3.0, -4.0)) + np.where(wlen >= 15.0, 2.0, np.where(wlen < 11.0, -3.0, 0.0))
    p10 = np.where(np.isfinite(etf_spk) & (etf_spk >= 1.12 * m_etf), 6.0, np.where(np.isfinite(etf_spk) & (etf_spk >= 0.98 * m_etf), 3.0, np.where(etf_spk < 0.80 * m_etf, -5.0, 0.0)))
    p11 = np.where(rzyezb >= 5.5 * m_rz, -7.0, np.where(rzyezb >= 3.5 * m_rz, -3.0, np.where((rzyezb > 0.01) & (rzyezb < 2.5 * m_rz), 4.0, 0.0)))
    p12 = np.where(np.isfinite(fh_z) & (fh_z <= -0.15), 4.0, np.where(np.isfinite(fh_z) & (fh_z >= 0.80), -5.0, 0.0))
    p13 = np.where(sw2ex >= 0.045, -6.0, np.where(sw2ex < 0.02, 4.0, 0.0))
    p14 = np.where(lhm >= 0.25, -12.0, np.where((lhd > 0) & (lhm < 0.10), 3.0, 0.0)) + np.where(org_sell >= 0.5, 4.0, 0.0)
    p15 = np.where((zb <= 0.26 * m_zb) & (zb3 <= 0.30 * m_zb) & (mew >= -0.003), 5.0, np.where((zb >= 0.36 * m_zb) | (zb3 >= 0.34 * m_zb) | (mew <= -0.012), -8.0, 0.0)) + np.where(damian < 4.5, -4.0, np.where(damian >= 16.0, 2.0, 0.0))
    p16 = np.where((mkt_amt >= 1.00) | (etf_r1 >= 0.008), 3.0, np.where((mkt_amt < 0.82) & (etf_r1 < -0.005), -4.0, 0.0))
    p17 = np.where(ff >= 0.88, 2.0, np.where(ff < 0.70, -3.0, 0.0)) + np.where(is20 == 0, 4.0, -6.0)
    p18 = np.where(epneg > 0.5, -8.0, 0.0) + np.where(clx > 0.5, -10.0, 0.0) + np.where(xqt > 0.5, -10.0, 0.0) + np.where(qsell > 0.5, -4.0, 0.0)

    pillars = [p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, p16, p17, p18]
    if drop_pillar and drop_pillar.startswith("p") and drop_pillar[1:].isdigit():
        idx = int(drop_pillar[1:]) - 1
        if 0 <= idx < len(pillars):
            pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(25.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_vec18")
    comp = pd.DataFrame({f"p{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def compute_sc_500vec(
    df: pd.DataFrame,
    perturb: dict[str, float] | None = None,
    drop_vec18_pillar: str | None = None,
    drop_w2_pillar: str | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    p = perturb or {}
    w2_pert = {k: v for k, v in p.items() if k in ("turn", "vpk", "ma20", "hr10", "amp", "zb", "lsh")}
    sc_w2, c1 = compute_w2_14f_pro(df, perturb=w2_pert if w2_pert else None)
    if drop_w2_pillar and drop_w2_pillar in c1.columns:
        sc_w2 = np.clip(sc_w2 - c1[drop_w2_pillar], 0.0, 100.0)
    sc_v18, c2 = compute_w2_vec18_ortho(df, perturb=perturb, drop_pillar=drop_vec18_pillar)
    sc = pd.Series(np.round(0.5 * sc_w2 + 0.5 * sc_v18, 2), index=df.index, name="sc_500vec")
    comp = pd.concat([c1.add_prefix("w2_"), c2], axis=1)
    comp["sc_w2"] = sc_w2
    comp["sc_vec18"] = sc_v18
    return sc, comp
