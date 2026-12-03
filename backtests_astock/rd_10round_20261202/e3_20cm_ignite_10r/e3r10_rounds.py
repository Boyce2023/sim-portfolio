#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3r10_rounds.py
Reproducible Round 1..9 milestone computation & locked red-team builder for run_e3_10round.py.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from e3r10_eval import SPLIT_IS, SPLIT_VAL, SPLIT_VAL_ALL, calc_mdd, eval_split_d15, select_s1_trades
from e3r10_exits import simulate_exit
from e3r10_scorecard import eval_2slot_mtm


def sim_tp20_ext8_vec(df: pd.DataFrame, d: dict[str, Any], base_h: int = 5, ext_h: int = 8, ext_min_cum: float | None = 0.0, tp: float = 0.20, sl: float = -0.08, brk_low: bool = True) -> tuple[list[float], list[int], list[str]]:
    T = d["T"]
    ht, ao, ah, al, ac = d["has_trade"], d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    is_zt, is_ldt = d["is_zt"], d["is_locked_dt"]
    gs, exs, rsns = [], [], []
    for r in df.itertuples(index=False):
        bti, jj = int(r.buy_ti), int(r.j)
        p_in = float(ac[bti, jj])
        if not (np.isfinite(p_in) and p_in > 0) or bti + 1 >= T:
            gs.append(np.nan); exs.append(-1); rsns.append("INVALID"); continue
        entry_low = float(al[bti, jj]) if np.isfinite(al[bti, jj]) else p_in * 0.94
        riding_zt = False; ex_i, ex_px, rsn = -1, np.nan, "MAX_H"
        cap_h = min(T - 1, bti + ext_h + 5)
        for tc in range(bti + 1, cap_h + 1):
            if not ht[tc, jj]: continue
            s_o = (not is_ldt[tc, jj]) and np.isfinite(ao[tc, jj])
            s_c = (not is_ldt[tc, jj]) and np.isfinite(ac[tc, jj])
            o_p, h_p, c_p = float(ao[tc, jj]), float(ah[tc, jj]), float(ac[tc, jj])
            age = tc - bti
            if riding_zt:
                if is_zt[tc, jj] and tc < cap_h: continue
                if s_c: ex_i, ex_px, rsn = tc, c_p, "ZT_BREAK"; break
                continue
            if s_c and c_p <= p_in * (1.0 + sl):
                ex_i, ex_px, rsn = tc, c_p, "SL8"; break
            if is_zt[tc, jj]:
                riding_zt = True
                if tc >= cap_h and s_c: ex_i, ex_px, rsn = tc, c_p, "ZT_CAP"; break
                continue
            if np.isfinite(h_p) and h_p >= p_in * (1.0 + tp):
                tp_px = p_in * (1.0 + tp)
                if s_o and o_p >= tp_px: ex_i, ex_px, rsn = tc, o_p, "TP_OPEN"; break
                if s_c: ex_i, ex_px, rsn = tc, tp_px, "TP_HIT"; break
            if s_c:
                cum = c_p / p_in - 1.0
                if brk_low and c_p < entry_low * 0.99:
                    ex_i, ex_px, rsn = tc, c_p, "BRK_LOW"; break
                if age >= base_h:
                    if age >= ext_h or ext_min_cum is None or cum < ext_min_cum:
                        ex_i, ex_px, rsn = tc, c_p, ("EXT_CLOSE" if age > base_h else "H5_CLOSE"); break
        if ex_i == -1:
            for tc in range(min(T - 1, bti + ext_h), T):
                if ht[tc, jj] and not is_ldt[tc, jj] and np.isfinite(ac[tc, jj]):
                    ex_i, ex_px, rsn = tc, float(ac[tc, jj]), "DEFER_LDT"; break
        gs.append((ex_px / p_in - 1.0) if (ex_i > bti and np.isfinite(ex_px)) else np.nan)
        exs.append(ex_i); rsns.append(rsn)
    return gs, exs, rsns


def build_rounds_1_to_9(df_all: pd.DataFrame, d: dict[str, Any], intr_iv: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    is_all = df_all[df_all["buy_date"] <= "2023-12-31"].copy()
    iv_all = df_all[df_all["buy_date"] <= "2025-06-30"].copy()
    rounds: list[dict[str, Any]] = []

    # Round 1: V2 IS Baseline
    m_r1 = (
        (is_all["cand_amt_wan"] >= 3000) & (is_all["float_mv_yi"] <= 90) & (is_all["ret1_sig"].between(0.04, 0.14))
        & ((is_all["vol_ma20_ratio"] >= 1.6) | (is_all["vol_prev_ratio"] >= 1.6)) & (is_all["r5_prev"] <= 0.15)
        & (is_all["v2_lead_drag"] == 1) & (is_all["v2_score"] >= 86.0)
    )
    r1 = is_all[m_r1].copy()
    r1["g_tmp"], r1["ex_tmp"], _ = sim_tp20_ext8_vec(r1, d, base_h=5, ext_h=5, ext_min_cum=None, tp=0.15)
    ev1 = eval_split_d15(r1, d, "g_tmp", "ex_tmp", rk_col="v2_score", bps_list=(50, 80), periods=[SPLIT_IS])
    rounds.append({
        "round": 1, "name": "现代生态V2基线解剖 (IS)",
        "change": "2020-08-24..2023-12-31 复现 B2_IGNITE_EOD (SC_B>=86, +4..+14%, TP15_ZTR H5)",
        "diagnosis": "59/124信号日被单槽占满阻塞；9笔触15%卖飞后10日均最高冲+26.89%；20/65(30.8%)弱票死拿4-5天白耗98个交易日。",
        "IS_50bps": ev1["50bps"]["IS_20_23"], "IS_80bps": ev1["80bps"]["IS_20_23"],
    })

    # Round 2: Entry Surgery (+3..+18%, relax gates, beat T+1 open)
    m_r2 = (
        (is_all["cand_amt_wan"] >= 3000) & (is_all["float_mv_yi"] <= 90) & (is_all["ret1_sig"].between(0.03, 0.18))
        & ((is_all["vol_ma20_ratio"] >= 1.2) | (is_all["vol_prev_ratio"] >= 1.2)) & (is_all["r5_prev"] <= 0.20)
        & (is_all["v2_score"] >= 84.0)
    )
    r2 = is_all[m_r2].copy()
    r2["g_tmp"], r2["ex_tmp"], _ = sim_tp20_ext8_vec(r2, d, base_h=5, ext_h=5, ext_min_cum=None, tp=0.15)
    ev2 = eval_split_d15(r2, d, "g_tmp", "ex_tmp", rk_col="v2_score", bps_list=(50, 80), periods=[SPLIT_IS])
    rounds.append({
        "round": 2, "name": "买点结构与启动力度手术 (IS)",
        "change": "放开v2_lead_drag硬门，放宽r5<=20%、量比>=1.2x、首动涨幅+3%..+18%，证伪T+1早盘分歧低吸(80bps仅1.66x/0.83x)",
        "diagnosis": "IS单仓从3.47x翻倍至7.38x(65->92笔)，但固定TP15与5日上限仍限制肥尾释放。",
        "IS_50bps": ev2["50bps"]["IS_20_23"], "IS_80bps": ev2["80bps"]["IS_20_23"],
    })

    # Round 3: Exit Tree Surgery (TP20 + H5 base + Ext8 if cum>=0) + VAL Node 1
    m_iv_r2 = (
        (iv_all["cand_amt_wan"] >= 3000) & (iv_all["float_mv_yi"] <= 90) & (iv_all["ret1_sig"].between(0.03, 0.18))
        & ((iv_all["vol_ma20_ratio"] >= 1.2) | (iv_all["vol_prev_ratio"] >= 1.2)) & (iv_all["r5_prev"] <= 0.20)
        & (iv_all["v2_score"] >= 84.0)
    )
    r3 = iv_all[m_iv_r2].copy()
    r3["g_tmp"], r3["ex_tmp"], _ = sim_tp20_ext8_vec(r3, d, base_h=5, ext_h=8, ext_min_cum=0.0, tp=0.20)
    ev3 = eval_split_d15(r3, d, "g_tmp", "ex_tmp", rk_col="v2_score", bps_list=(50, 80), periods=[SPLIT_IS, SPLIT_VAL, SPLIT_VAL_ALL])
    rounds.append({
        "round": 3, "name": "非对称卖点树升级 TP20_H5_EXT8 + VAL节点1",
        "change": "拆掉15%天花板改为+20%止盈+涨停无上限续骑；前5日宽容洗盘、第5日盈利>=0%延至8日否则平仓",
        "diagnosis": "实证否决T+1/T+2早斩(误杀低吸回踩)；IS扩至8.52x(EW=21.15x)，VAL节点1从TP15的1.05x大增至1.727x(MDD 39.4%->28.0%)。",
        "IS_50bps": ev3["50bps"]["IS_20_23"], "VAL_ex924_50bps": ev3["50bps"]["VAL_24_25H1"], "VAL_ex924_80bps": ev3["80bps"]["VAL_24_25H1"],
    })

    # Round 4 & 5: 287 PIT Factor Scan & SC_R10_20CM Scorecard
    m_iv_base = (
        (iv_all["cand_amt_wan"] >= 3000) & (iv_all["float_mv_yi"] <= 90) & (iv_all["ret1_sig"].between(0.03, 0.18))
        & ((iv_all["vol_ma20_ratio"] >= 1.2) | (iv_all["vol_prev_ratio"] >= 1.2)) & (iv_all["r5_prev"] <= 0.20)
    )
    r5 = iv_all[m_iv_base & (iv_all["score"] >= 80.0) & (iv_all["buy_date"] <= "2023-12-31")].copy()
    r5["g_tmp"], r5["ex_tmp"], _ = sim_tp20_ext8_vec(r5, d, base_h=5, ext_h=8, ext_min_cum=0.0, tp=0.20)
    ev5 = eval_split_d15(r5, d, "g_tmp", "ex_tmp", rk_col="score", bps_list=(50, 80), periods=[SPLIT_IS])
    rounds.append({"round": 4, "name": "全维度287项PIT因子海选 (IS)", "change": "在V2 244因子上新增43项结构因子(板块20cm梯队/加速/筹码真空/深跌120d/昨日20cm溢价/炸板率/机构>游资)", "diagnosis": "IS确认d1_th_r1_accel(t=+22.4)/d7_th_org_gt_cap(t=+10.6)/d4_deep_dd120(t=+11.0)/d4_pb_mrq(t=-9.6)正交有效，kpl_add_20d实为负毒药。", "n_unique_factors": 287})
    rounds.append({
        "round": 5, "name": "零饱和0 至 100正交打分卡 SC_R10 >= 80 (IS)",
        "change": "Base=36+64=100零饱和，剔除KPL被动追高与高PB，融入板块加速/机构占优/20cm活性基因，设门槛>=80",
        "diagnosis": "IS 6档严格单调(Spearman=0.221, <50 -1.43% 演进至 >=90 +5.42% 胜率74.4%)；IS按日EW跃升至95.47x，S1达8.86x(MDD 24.6%)。",
        "IS_50bps": ev5["50bps"]["IS_20_23"], "IS_80bps": ev5["80bps"]["IS_20_23"],
    })

    # Round 6: Ecological Empty-Position Lights + VAL Node 2
    r6 = iv_all[m_iv_base & iv_all["eco_pass"] & (iv_all["score"] >= 80.0)].copy()
    r6["g_tmp"], r6["ex_tmp"], _ = sim_tp20_ext8_vec(r6, d, base_h=5, ext_h=8, ext_min_cum=0.0, tp=0.20)
    ev6 = eval_split_d15(r6, d, "g_tmp", "ex_tmp", rk_col="score", bps_list=(50, 80), periods=[SPLIT_IS, SPLIT_VAL, SPLIT_VAL_ALL])
    rounds.append({
        "round": 6, "name": "大盘与20cm生态空仓红绿灯 + VAL节点2",
        "change": "锁定3条简洁空仓灯: 创业板指偏离MA20>-4%(红灯地板dd20<=-11%豁免) & 跌停<35 & 炸板率<45%",
        "diagnosis": "IS单仓从8.86x飙升至16.84x(MDD 24.6% 降至 18.9%, Calmar 7.13)；VAL节点2稳步升至2.649x(ex3 1.435x, 80bps 2.427x)。",
        "IS_50bps": ev6["50bps"]["IS_20_23"], "VAL_ex924_50bps": ev6["50bps"]["VAL_24_25H1"], "VAL_ex924_80bps": ev6["80bps"]["VAL_24_25H1"],
    })

    # Round 7: Top-1 Tie-Breaker + Dynamic Switch Reject + 2-Slot S2
    s2_iv = eval_2slot_mtm(r6, d, "g_tmp", "ex_tmp", "score", 50, [SPLIT_IS, SPLIT_VAL])
    rounds.append({
        "round": 7, "name": "同日Top 1精调 + 换仓证伪 + 双仓并行 (IS/VAL)",
        "change": "同分优先低流通市值；实证动态换仓(16.03x<16.84x)因摩擦负增益予否决；增配双槽 S2 并行方案",
        "diagnosis": "S1 IS达16.84x(ex3=7.09x, EW=91.96x, Calmar=7.13)；双槽 S2 IS达7.75x(ex3=4.87x, 108笔, MDD=18.3%), VAL达2.44x(56笔)。",
        "IS_50bps": ev6["50bps"]["IS_20_23"], "S2_IS_VAL_50bps": s2_iv,
    })

    # Round 8: Liquidity Tiers & Real 5m Bar Fidelity
    r8_40 = r6[(r6["cand_amt_wan"] >= 4000) & (r6["buy_date"] <= "2023-12-31")]
    ev8_40 = eval_split_d15(r8_40, d, "g_tmp", "ex_tmp", rk_col="score", bps_list=(50,), periods=[SPLIT_IS])["50bps"]["IS_20_23"]
    rounds.append({
        "round": 8, "name": "微观流动性容量与真实5分钟K线保真 (IS+VAL)",
        "change": "验证3000w/4000w/5000w门槛，调取Baostock 87/88笔IS+VAL真实5m K线逐bar回放",
        "diagnosis": "amt>=4000w中位成交7980w得IS 15.78x(EW 113.21x, MDD 18.4%)；14:55买价较15:00收盘均值便宜12.69bps，5m回放与日线OHLC均值仅差+0.048pp。",
        "IS_amt4000w_50bps": ev8_40, "intraday_5m_IS_VAL": intr_iv,
    })

    # Round 9: Full Red-Team Stress & Lock on IS+VAL
    red_iv = {}
    pool_iv = iv_all[m_iv_base & iv_all["eco_pass"] & (iv_all["score"] >= 72.0)].copy()
    pool_iv["g_tmp"], pool_iv["ex_tmp"], _ = sim_tp20_ext8_vec(pool_iv, d, base_h=5, ext_h=8, ext_min_cum=0.0, tp=0.20)
    red_iv["friction_matrix"] = eval_split_d15(pool_iv[pool_iv["score"] >= 80.0], d, "g_tmp", "ex_tmp", rk_col="score", bps_list=(30, 50, 80, 100, 120), periods=[SPLIT_IS, SPLIT_VAL, SPLIT_VAL_ALL])
    is_m = pool_iv["buy_date"] <= "2023-12-31"
    base_pct = float((pool_iv.loc[is_m, "score"] >= 80.0).mean())
    loo = []
    for pc in ["p1_theme_thrust", "p2_dragon_switch", "p3_stag_gene", "p4_eff_anticrowd", "p5_cap_val_inst", "p6_mkt_eco"]:
        ab = pool_iv.copy(); ab["ab_sc"] = ab["score"] - ab[pc]
        qt = float(np.quantile(ab.loc[is_m, "ab_sc"], 1.0 - base_pct))
        ev_ab = eval_split_d15(ab[ab["ab_sc"] >= qt], d, "g_tmp", "ex_tmp", rk_col="ab_sc", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
        loo.append({"dropped": pc, "thr": round(qt, 2), "IS_mult": ev_ab["IS_20_23"]["s1_mult"], "IS_ex3": ev_ab["IS_20_23"]["s1_ex3_mult"], "VAL_mult": ev_ab["VAL_24_25H1"]["s1_mult"], "VAL_ex3": ev_ab["VAL_24_25H1"]["s1_ex3_mult"]})
    red_iv["pillar_ablation"] = loo
    neigh = []
    for lbl, lo_s in [("score>=76", 76.0), ("score>=78", 78.0), ("score>=80 (LOCKED)", 80.0), ("score>=82", 82.0), ("score>=84", 84.0)]:
        ev_n = eval_split_d15(pool_iv[pool_iv["score"] >= lo_s], d, "g_tmp", "ex_tmp", rk_col="score", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
        neigh.append({"variant": lbl, "IS": ev_n["IS_20_23"], "VAL_ex924": ev_n["VAL_24_25H1"]})
    red_iv["score_neighborhood"] = neigh
    rounds.append({
        "round": 9, "name": "全维度红队压测与VAL节点3彻底锁参",
        "change": "完成30..120bps、6柱留一消融、score 76..84邻域与2020-2025H1逐年检验，锁定全部参数",
        "diagnosis": "全6柱缺一不可(缺P5跌至2.65x, 缺P3 VAL跌至1.08x)；120bps高摩擦下IS 11.11x / VAL 2.16x仍稳盈利，锁定全部参数进入Round 10盲测开箱。",
        "IS_50bps": ev6["50bps"]["IS_20_23"], "VAL_ex924_50bps": ev6["50bps"]["VAL_24_25H1"],
    })
    return rounds, red_iv
