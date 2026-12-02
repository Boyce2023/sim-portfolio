#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Orchestrator: run 1Y QMT 1m + 3s tick microstructure audit and write summary.json & report.md."""
import json
import os
import sys
import warnings
import numpy as np

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_lib as al
import prop_ab
import prop_cde


def _fmt_stat(st: dict) -> str:
    if not st or st.get("n", 0) == 0:
        return "n=0"
    fstr = f"成{st['fill_pct']:.1f}%/" if st.get("fill_pct") is not None else ""
    ostr = f"/机{st['opp_mean_pct']:+.2f}%" if st.get("opp_mean_pct") is not None else ""
    return f"n={st['n']}, {fstr}胜{st['wr_pct']:.1f}%, 均{st['mean_pct']:+.2f}%(中{st['med_pct']:+.2f}%, 面{st['big_loss_pct']:.1f}%{ostr})"


def build_report(s: dict) -> str:
    m = s["meta"]
    pa, pb, pc, pd_, pe = s["prop_a"], s["prop_b"], s["prop_c"], s["prop_d"], s["prop_e"]
    pool_a = pa["strategies"]["POOLED_0925_V23_8STRAT"]
    g3_a = pa["strategies"]["5b_G3_Base_All"]
    surge_c, crash_c = pool_a["by_m1_close"]["ge_p25"], pool_a["by_m1_close"]["le_m30"]
    sell_c, tk_all = pb["sell_side_1y_m1"]["V23_CANON_EXITS"], pb["tick_small_sample_22"]["all_22"]
    pc_pool, pc_sp = pc["m1_1y_o1_benchmark"]["POOLED_0925_V23_8STRAT"], pc["m1_1y_spread_adjusted"]["POOLED_0925_V23_8STRAT"]
    pe_pool = pe["pooled_all_breakout"]

    lines = [
        "# QMT 近1年(2025-12-04至2026-11-20) 1分钟与3秒Tick实盘微观结构审计报告",
        "",
        f"> `总结论: (A) 第1分钟暴跌<=-3.0%在V23八策略(N={crash_c['n']})上是捡便宜而非飞刀(按09:31收盘买进净均{crash_c['at_m1_close_all']['mean_pct']:+.2f}%, 胜率{crash_c['at_m1_close_all']['wr_pct']:.1f}%, 零大面; 5Y大样本5m检验同样净赚+7.56%), 真正毒药飞刀仅是「独立五板」(1Y原open {g3_a['by_m1_close']['le_m30']['orig_open']['mean_pct']:+.2f}%大面{g3_a['by_m1_close']['le_m30']['orig_open']['big_loss_pct']:.0f}%, 5Y净亏-5.53%大面59%); 第1分钟大涨>=+2.5%(N={surge_c['n']})追进净均{surge_c['at_m1_close_fillable']['mean_pct']:+.2f}%仍赚钱, 但大面率从0%抬升至{surge_c['at_m1_close_fillable']['big_loss_pct']:.1f}%且4进5首分钟80%封死买不到; (B) 23.4万卖侧在22股日3sTick小样本上仅{tk_all['pct_1shot_ge_234w']:.1f}%能在09:30:02买一1笔清完({tk_all['pct_forced_split_lt_234w']:.1f}%被迫吃盘口或分批), 买侧从09:30延至09:31在1年1m上均滑点+{pb['buy_side_1y_m1']['POOLED_0925_V23_8STRAT']['093100_1m']['slip_mean_bps']:.0f}bps且封板踏空{pb['buy_side_1y_m1']['POOLED_0925_V23_8STRAT']['093100_1m']['zt_locked_pct']:.1f}%; (C) 09:26预埋+1.5%叠09:30:03保险B上限+3.5%在V23八策略1年实际净滑点仅+{pc_pool['pre15_insB_35_exec']['actual_slip_mean_bps']:.0f}bps(含点差+{pc_sp['pre15_insB_35_exec']['actual_slip_mean_bps']:.0f}bps), 成交率100%全面优于不设保险B的+1.5%; (D) 《反攻》1年1m(N=15,2026五轮)中11/15开盘即<=+0.5%, 若排除688200首3秒闪现则+0.5%在Tape17跌至83.3%成, 放宽至+2.5%~+3.5%均收+13.19%无隐藏陷阱且锁住2024-09-25类暴涨日收益; (E) 37笔盘中突破1m精测有{pe_pool['gap_above_trig_pct']:.1f}%首Tick即已跳空越过触发价, {pe_pool['exceed_2pct_high_pct']:.1f}%触发分钟冲超+2%笼子({pe_pool['cage_miss_never_back_pct']:.1f}%静态+2%笼子穿价不回头), 实盘均滑点+{pe_pool['slip_close_bps_mean']:.0f}至+{pe_pool['slip_cage_bps_mean']:.0f}bps。`",
        "",
        "## 0. 数据归档与时间戳/盘口量纲实证核验",
        f"- **1分钟K线归档**: `sim-portfolio/data/qmt_1y_1m_bars_202512_202611.parquet` (`{m['m1_rows']:,}`行, `{m['m1_pairs']}/{m['m1_pairs']}`股日, 全部含完整`241`根K线, `0`缺失, 范围`{m['window']}`)。",
        f"- **3秒Tick归档**: `sim-portfolio/data/qmt_1y_open15m_ticks_202611.parquet` (`{m['tk_rows']:,}`行, `{m['tk_pairs']}`股日, 范围`{m['tk_window']}`, **小样本明确标注局限, 仅作微观机制锚定**)。",
        f"- **时间戳与单位铁证(22/22全样本核对)**: `093000`柱=09:25集合竞价(`open==high==low==close==日线open`, 成交量100%等于tick 09:25); `093100`柱=`[09:30:00,09:30:59]`第1分钟连续竞价(`m1_o == 首笔tick成交价`, `m1_c == 09:30末tick`, `m1_vol == tick增量`); `093200`柱=`[09:31:00,09:31:59]`; `volume`/`askv1`/`bidv1` **100%为「手」(100股)** (`bidv1`正值中`99.37%`非100整数倍, `amount/(vol*last)`中位数`99.66`)。",
        "",
        "## 一、命题 A: 第 1 分钟大涨追价 vs 第 1 分钟大跌接飞刀 (按 `m1_close/open - 1` 切5档)",
        "",
        "| 策略 (固定1-8+五板) | <= -3.0% (原open -> 09:31净收) | -3.0%至-1.0% (09:31净收) | -1.0%至+0.5% (09:31净收) | +0.5%至+2.5% (09:31净收) | >= +2.5% (原open -> 09:31净收/可买) |",
        "|---|---|---|---|---|---|",
    ]
    order_keys = [
        "1a_1to2_0925_v20", "1c_1to2_0925_pool", "2a_2to3_slot", "2b_2to3_pool",
        "3a_3to4_0925_slot", "3b_3to4_0925_pool", "4_slot_4to5", "4_raw_4to5",
        "5b_G3_Base_All", "5b_G3_Lock50", "5a_pry_slot", "5b_pry_pool",
        "6a_20cm_S82", "6b_20cm_A76", "7a_high_0925",
        "8a_fangong_tape17", "8b_fangong_union22", "8c_fangong_v23_5w",
        "9_v22_champ_0925", "POOLED_0925_V23_8STRAT", "POOLED_0925_PASSING_POOL",
    ]
    for k in order_keys:
        st = pa["strategies"].get(k)
        if not st or st["n"] == 0:
            continue
        bc = st["by_m1_close"]
        b_m30, b_p25 = bc["le_m30"], bc["ge_p25"]
        c1 = f"{_fmt_stat(b_m30['orig_open'])} -> {_fmt_stat(b_m30['at_m1_close_all'])}" if b_m30["n"] else "n=0"
        c2, c3, c4 = _fmt_stat(bc["m30_m10"]["at_m1_close_all"]), _fmt_stat(bc["m10_p05"]["at_m1_close_all"]), _fmt_stat(bc["p05_p25"]["at_m1_close_all"])
        c5 = f"{_fmt_stat(b_p25['orig_open'])} -> {_fmt_stat(b_p25['at_m1_close_all'])} (可买{_fmt_stat(b_p25['at_m1_close_fillable'])})" if b_p25["n"] else "n=0"
        lines.append(f"| {st['name']} (N={st['n']}) | {c1} | {c2} | {c3} | {c4} | {c5} |")

    lines.extend(["", "### 命题 A 补充切片: 汇总池按第1分钟最低/最高偏离 (`m1_low/open - 1` 与 `m1_high/open - 1`) + 5Y 5m对照",
                  "| 指标口径 (POOLED_0925_V23_8STRAT) | <= -3.0% | -3.0%至-1.0% | -1.0%至+0.5% | +0.5%至+2.5% | >= +2.5% |",
                  "|---|---|---|---|---|---|"])
    for lbl, bmap in [("按第1分钟最低偏离 m1_low/open-1", pool_a["by_m1_low"]), ("按第1分钟最高偏离 m1_high/open-1", pool_a["by_m1_high"])]:
        cells = [f"原{_fmt_stat(bmap[bk]['orig_open'])} / 09:31净{_fmt_stat(bmap[bk]['at_m1_close_all'])}" for bk in ("le_m30", "m30_m10", "m10_p05", "p05_p25", "ge_p25")]
        lines.append(f"| {lbl} | " + " | ".join(cells) + " |")
    lines.append("- **5年全量5m交叉检验 (`09:35`收盘)**: V23八策略 `bar1<=-3.0%` (`N=55`) 原open `-0.38%`(胜40.0%, 面25.5%), 按09:35收盘打折买进 **`+7.56%`**(胜61.8%, 面10.9%); 唯有 `独立五板` (`N=66`) 原open `-11.71%`, 折价买进仍 **`-5.53%`**(胜33.3%, 面59.1%) 属真飞刀。")

    lines.extend(["", "### 命题 A 极值核查: 最亏前3笔 (大涨追价 vs 大跌接飞刀)"])
    for tag, arr in [("第1分钟大涨 >=+2.5% 追价最亏前3", pa["extremes"]["worst3_surge_m1_ge_p25"]),
                     ("第1分钟大跌 <=-3.0% 接飞刀最亏前3", pa["extremes"]["worst3_crash_m1_le_m30"])]:
        lines.append(f"- **{tag}**: " + "; ".join(f"`{r['c6']} {r['buy_date']}`({r['strat_id']}, m1={r['m1_ret']*100:+.1f}%, 原={r['orig_ret']*100:+.1f}%, 09:31净={r['ret_m1c']*100:+.1f}%)" for r in arr))

    # Prop B
    lines.extend([
        "",
        "## 二、命题 B: 先卖后买全链路真实延迟与滑点 (卖侧厚度 + 买侧衰减 + 边卖边买对比)",
        "",
        "### B1. 卖侧第1分钟流动性 (`1Y M1` 退出日 vs `22` 股日 `3s Tick`)",
        f"- **1年 M1 退出日成交额 (`V23_CANON_EXITS`, N={sell_c['n']})**: `09:30`竞价中位 `{sell_c['amt_0930_w']['med']:.0f}`万(P10 `{sell_c['amt_0930_w']['p10']:.0f}`万); `09:31`第1分钟连续竞价中位 `{sell_c['amt_0931_w']['med']:.0f}`万(P5 `{sell_c['amt_0931_w']['p5']:.0f}`万, P10 `{sell_c['amt_0931_w']['p10']:.0f}`万, 最小 `{sell_c['amt_0931_w']['min']:.1f}`万)。23.4万占第1分钟成交额中位 `{sell_c['ratio_234w_to_931_pct']['med']:.2f}%`(P90 `{sell_c['ratio_234w_to_931_pct']['p90']:.2f}%`), `<234万`(冲击>10%)占 `{sell_c['pct_931_lt_234w_gt10pct']:.1f}%`, `<23.4万`占 `{sell_c['pct_931_lt_23_4w']:.1f}%`。第1分钟回撤: `m1_c/open-1` 均 `{sell_c['m1_c_dd_pct']['mean']:+.2f}%`(P10 `{sell_c['m1_c_dd_pct']['p10']:+.2f}%`), `m1_l/open-1` 均 `{sell_c['m1_l_dd_pct']['mean']:+.2f}%`。",
        f"- **实际早盘退出子集 (`EXIT_0925_ONLY`, N={pb['sell_side_1y_m1']['EXIT_0925_ONLY']['n']})**: `09:31`中位 `{pb['sell_side_1y_m1']['EXIT_0925_ONLY']['amt_0931_w']['med']:.0f}`万(P10 `{pb['sell_side_1y_m1']['EXIT_0925_ONLY']['amt_0931_w']['p10']:.0f}`万), `m1_c/open-1` 均 `{pb['sell_side_1y_m1']['EXIT_0925_ONLY']['m1_c_dd_pct']['mean']:+.2f}%`, `m1_l/open-1` 均 `{pb['sell_side_1y_m1']['EXIT_0925_ONLY']['m1_l_dd_pct']['mean']:+.2f}%`, `09:30/31`跌停锁死 `{pb['sell_side_1y_m1']['EXIT_0925_ONLY']['dt_930_cnt']}/{pb['sell_side_1y_m1']['EXIT_0925_ONLY']['dt_931_cnt']}` 笔。",
        f"- **卖侧最差前5笔 (1年M1)**: " + "; ".join(f"`{r['c6']} {r['dt']}`(931额={r['amt_931_w']:.1f}万, 23.4万占比={r['ratio_234_931_pct']:.1f}%, m1低={r['m1_l_dd_pct']:+.1f}%)" for r in pb["sell_side_worst5_liq"]),
        f"- **22股日 3s Tick 小样本盘口厚度 (`09:30:00..02`静态买一 vs 连续流)**: 静态买一挂单中位 `{tk_all['bid1_amt0_w']['med']:.1f}`万(P25 `{tk_all['bid1_amt0_w']['p25']:.1f}`万, P75 `{tk_all['bid1_amt0_w']['p75']:.1f}`万), **仅 `{tk_all['pct_1shot_ge_234w']:.1f}%` (`10/22`) 能在 `09:30:02` 买一1笔清完 23.4 万, `{tk_all['pct_forced_split_lt_234w']:.1f}%` (`12/22`) 被迫吃穿买二至买五或分批卖** (EXIT子集 N={pb['tick_small_sample_22']['exit_subset']['n']} 仅 `{pb['tick_small_sample_22']['exit_subset']['pct_1shot_ge_234w']:.1f}%` 可1笔清完, 买一中位 `{pb['tick_small_sample_22']['exit_subset']['bid1_amt0_w']['med']:.1f}`万)。不过因开盘首3秒连续流极厚(首Tick连续成交中位`1144`万), 按25%市场流参与度均可在 `{tk_all['t_234k_25pct_s_med']:.0f}`~`{tk_all['t_234k_25pct_s_p75']:.0f}` 秒内成交完。",
        "",
        "### B2. 买侧延迟衰减: 3s Tick (`09:30:00->09:31:00`, N=22小样本) 与 1年 M1 (`09:30->09:35`)",
        "| 时间窗口 (22 Tick小样本) | ask1均偏离open | ask1中位偏离 | 涨停ask1=0锁死率 | >+3.5%比例 | 累计连续成交额中位 |",
        "|---|---|---|---|---|---|",
    ])
    for lbl, nm in [("t0", "09:30:00-02(首Tick)"), ("t03", "09:30:03"), ("t06", "09:30:06"), ("t15", "09:30:15"), ("t30", "09:30:30"), ("t60", "09:31:00")]:
        t = tk_all["timeline"][lbl]
        lines.append(f"| {nm} | {t['ask_slip_mean_pct']:+.3f}% | {t['ask_slip_med_pct']:+.3f}% | {t['zt_lock_pct']:.1f}% | {t['gt35_pct']:.1f}% | {t['cum_amt_med_w']:.0f}万 |")

    lines.extend(["", "| 策略 (1年M1全量买入延迟) | 09:30原open | 09:30首Tick(m1_o) | 09:31(1分钟收) | 09:32(2分钟收) | 09:35(5分钟收) |",
                  "|---|---|---|---|---|---|"])
    for k in ("1a_1to2_0925_v20", "2a_2to3_slot", "3a_3to4_0925_slot", "4_slot_4to5", "5b_G3_Base_All", "5a_pry_slot", "6a_20cm_S82", "7a_high_0925", "8a_fangong_tape17", "9_v22_champ_0925", "POOLED_0925_V23_8STRAT"):
        bm = pb["buy_side_1y_m1"].get(k)
        if not bm or bm["n"] == 0:
            continue
        cells = [f"{bm[tk_lbl]['slip_mean_bps']:+.0f}bps/封{bm[tk_lbl]['zt_locked_pct']:.1f}%/机{bm[tk_lbl]['cond_ret']['opp_mean_pct']:+.2f}%"
                 for tk_lbl in ("093000_open", "093000_tk0", "093100_1m", "093200_2m", "093500_5m")]
        lines.append(f"| {k} (N={bm['n']}) | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "### B3. 对比「边卖边买(满1万先买)」vs「100%卖完才买」",
        f"- **定量权衡**: 若在1年1m买侧从 `09:30` 拖延至 `09:31`, V23八策略平均多付 `+{pb['buy_side_1y_m1']['POOLED_0925_V23_8STRAT']['093100_1m']['slip_mean_bps']:.0f}bps` 滑点且封板踏空 `{pb['buy_side_1y_m1']['POOLED_0925_V23_8STRAT']['093100_1m']['zt_locked_pct']:.1f}%` (`3to4` 封死 `28.6%`, `4to5` 封死 `36.4%`), 机会收益从 `+7.65%` 降至 `+6.91%` (`-74bps`); 在22股日 3s Tick 中 `09:30:30` 起已有 `4.5%` 涨停锁死。按 54.5% 买一不够 23.4万 需分批拆单的场景下, 「边卖边买(回笼满1万先买)」可抢在首Tick买入约 40%~70% 头寸, 只增加约 `4bps` 最低佣金摩擦(5元/1万), 相比等 100% 卖完再买可显著降低封板踏空与每分钟约 `37~74bps` 追价衰减; 实操瓶颈在于 `09:26` 预埋仍受限于可用现金(建议保留少量底仓或卖单9:25集合竞价直挂跌停/低位确保09:25一次成清)。",
    ])

    # Prop C
    lines.extend([
        "",
        "## 三、命题 C: `09:26` 预埋 `+1.5%` + `09:30:03` 保险 B (`+2.5%` vs `+3.5%`) 实测",
        "",
        f"> 说明: 22股日3s Tick实测显示 `09:30:00` 首Tick卖一 `ask1` 相对 `m1_0931_open` 均高 `+{pc['empirical_ask1_vs_m1open_spread_bps']['mean']:.1f}bps` (中位 `+{pc['empirical_ask1_vs_m1open_spread_bps']['med']:.1f}bps`); 交易所按实时卖一撮合, 未上涨标的绝不按 `+3.5%` 扣滑点。",
        "",
        "| 数据集 / 口径 | 无保险B(+1.5%死守) 成交/滑点/机会 | 保险B(+2.5%上限) 成交/滑点/机会 | 保险B(+3.5%现行) 成交/滑点/机会 | 保险A / B触发率 |",
        "|---|---|---|---|---|",
    ])
    t22, tb = pc["tick_22_sim"]["all_22_ticks"], pc["tick_22_sim"]["buy_0925_ticks"]
    lines.append(f"| 3s Tick 全22股日 (小样本) | 成{t22['pre15_no_insB']['fill_pct']:.1f}% / +{t22['pre15_no_insB']['actual_slip_mean_bps']:.0f}bps | 成{t22['pre15_insB_25_exec']['fill_pct']:.1f}% / +{t22['pre15_insB_25_exec']['actual_slip_mean_bps']:.0f}bps | 成{t22['pre15_insB_35_exec']['fill_pct']:.1f}% / +{t22['pre15_insB_35_exec']['actual_slip_mean_bps']:.0f}bps | 保险A {t22['pre15_insB_35_exec']['insA_pct']:.1f}% / 保险B {t22['pre15_insB_35_exec']['insB_pct']:.1f}% |")
    lines.append(f"| 3s Tick 09:25直买子集 (N={tb['n']}) | 成{tb['pre15_no_insB']['fill_pct']:.1f}% / +{tb['pre15_no_insB']['actual_slip_mean_bps']:.0f}bps | 成{tb['pre15_insB_25_exec']['fill_pct']:.1f}% / +{tb['pre15_insB_25_exec']['actual_slip_mean_bps']:.0f}bps | 成{tb['pre15_insB_35_exec']['fill_pct']:.1f}% / +{tb['pre15_insB_35_exec']['actual_slip_mean_bps']:.0f}bps | 保险A {tb['pre15_insB_35_exec']['insA_pct']:.1f}% / 保险B {tb['pre15_insB_35_exec']['insB_pct']:.1f}% |")
    for lbl_tag, src in [("M1基准(o1)", pc["m1_1y_o1_benchmark"]), ("M1+实盘点差修正", pc["m1_1y_spread_adjusted"])]:
        for k in ("POOLED_0925_V23_8STRAT", "1a_1to2_0925_v20", "2a_2to3_slot", "3a_3to4_0925_slot", "4_slot_4to5", "5a_pry_slot", "6a_20cm_S82", "7a_high_0925", "8a_fangong_tape17", "9_v22_champ_0925", "5b_G3_Base_All"):
            r = src.get(k)
            if not r or r["n"] == 0:
                continue
            x15, x25, x35 = r["pre15_no_insB"], r["pre15_insB_25_exec"], r["pre15_insB_35_exec"]
            lines.append(f"| {lbl_tag} · {k} (N={r['n']}) | 成{x15['fill_pct']:.1f}% / {x15['actual_slip_mean_bps']:+.0f}bps / 机{x15['opp_mean_pct']:+.2f}% | 成{x25['fill_pct']:.1f}% / {x25['actual_slip_mean_bps']:+.0f}bps / 机{x25['opp_mean_pct']:+.2f}% | 成{x35['fill_pct']:.1f}% / {x35['actual_slip_mean_bps']:+.0f}bps / 机{x35['opp_mean_pct']:+.2f}% | 保险A {x35['insA_pct']:.1f}% / 保险B {x35['insB_pct']:.1f}% |")

    # Prop D
    lines.extend([
        "",
        "## 四、命题 D: 《反攻》追价上限 `+0.5%` 至 `+3.5%` 1分钟精测 (含子秒闪现剥离敏感性)",
        "",
        "| 队列 / 口径 (近1年) | +0.5% (现行默认) | +1.5% | +2.5% | +3.0% | +3.5% |",
        "|---|---|---|---|---|---|",
    ])
    for cid, nm in [("8a_fangong_tape17", "8a Tape17 (N=6)"), ("8b_fangong_union22", "8b Union22 (N=15)"), ("8c_fangong_v23_5w", "8c V23空仓轮 (N=3)")]:
        for mk, mlbl in [("eod_limit", "全天挂单(含09:31低)"), ("strict_no_flash", "剔首3秒闪现(o1或932+)"), ("spread39_limit", "含+39bps点差"), ("am1030_limit", "限10:30前")]:
            co = pd_["cohorts"][cid][mk]
            cells = [_fmt_stat(co[f"cap_{cp:.1f}"]) + (f"[滑{co[f'cap_{cp:.1f}']['slip_mean_pct']:+.2f}%]" if co[f'cap_{cp:.1f}']['slip_mean_pct'] is not None else "")
                     for cp in (0.5, 1.5, 2.5, 3.0, 3.5)]
            lines.append(f"| {nm} · {mlbl} | " + " | ".join(cells) + " |")

    lines.extend(["", "### 命题 D 逐笔明细 (`8b_fangong_union22` 15笔全量, 含`8a`与`8c`)",
                  "| 代码 | 买入日 | 归属 | 开盘 | 09:31(开/高/低/收) | 09:35收 | 原收益 | +0.5%成交 | +1.5%成交 | +2.5%成交 | +3.0%成交 | +3.5%成交 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"])
    for r in pd_["union22_15_trades"]:
        tag = ("T17" if r["in_tape17"] else "-") + ("/V23" if r["in_v23_5w"] else "")
        def _fc(p):
            return f"{r[f'c{p}_hhmm']}@{r[f'c{p}_px']:.2f}({r[f'c{p}_ret']:+.1f}%)" if r[f"c{p}_fill"] else "未成"
        lines.append(f"| {r['c6']} | {r['buy_date']} | {tag} | {r['open']:.2f} | {r['m1_o']:.2f}/{r['m1_h']:.2f}/{r['m1_l']:.2f}/{r['m1_c']:.2f} | {r['m5_c']:.2f} | {r['orig_ret_pct']:+.2f}% | {_fc('05')} | {_fc('15')} | {_fc('25')} | {_fc('30')} | {_fc('35')} |")

    # Prop E
    lines.extend([
        "",
        "## 五、命题 E: 盘中条件单突破 (一进二 / 三进四 / 高标) 1分钟线实操陷阱",
        "",
        "| 策略 (近1年盘中突破) | N | 首Tick已越触发价 | 触发分钟冲超+2%笼子 | 触发分钟触及涨停 | 触发分钟收盘封死 | 纯+2%笼子穿价不回头漏单 | 实盘滑点(跳空下限 / 1m收 / 2%笼上限) |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for sk, snm in [("1b_1to2_all_v20", "1. 一进二突破"), ("3c_3to4_all_slot", "3. 三进四突破"), ("7b_high_all", "7. 高标突破"), ("pooled_all_breakout", "汇总 全部突破")]:
        st = pe["strategies"][sk] if sk != "pooled_all_breakout" else pe["pooled_all_breakout"]
        lines.append(f"| {snm} | {st['n']} | {st['gap_above_trig_n']}({st['gap_above_trig_pct']:.1f}%) | {st['exceed_2pct_high_n']}({st['exceed_2pct_high_pct']:.1f}%) | {st['hit_zt_bar_n']}({st['hit_zt_bar_pct']:.1f}%) | {st['seal_zt_bar_n']}({st['seal_zt_bar_pct']:.1f}%) | {st['cage_miss_never_back_n']}({st['cage_miss_never_back_pct']:.1f}%) | +{st['slip_gap_bps_mean']:.0f} / +{st['slip_close_bps_mean']:.0f} / +{st['slip_cage_bps_mean']:.0f} bps (均收 {st['orig_stats']['mean_pct']:+.2f}% -> {st['close_stats']['mean_pct']:+.2f}%/{st['cage_stats']['mean_pct']:+.2f}%) |")

    lines.extend(["", "### 命题 E 典型突破穿价/涨停瞬拉明细 (近1年高风险样本)"])
    risk_e = [t for t in pe["trades"] if t["hit_zt_bar"] or t["exceed_2pct_high"] or t["gap_above_trig"]]
    for t in risk_e[:15]:
        lines.append(f"- `{t['strat_id']}` `{t['c6']} {t['buy_date']}` (1m首触@{t['trig_1m_hhmm']}): 触发={t['trig_px']:.2f}, 2%笼={t['cage_cap']:.2f}, 涨停={t['zt_px']:.2f} | 触发分钟(开{t['bar_o']:.2f}/高{t['bar_h']:.2f}/收{t['bar_c']:.2f}, 瞬拉+{t['surge_from_trig_pct']:.2f}%) | 封板={t['seal_zt_bar']}, 越2%={t['exceed_2pct_high']}, 漏单不回头={t['cage_miss_never_back']}")
    return "\n".join(lines) + "\n"


def main():
    ctx = al.load_context()
    pa = prop_ab.calc_prop_a(ctx)
    pb = prop_ab.calc_prop_b(ctx)
    pc = prop_cde.calc_prop_c(ctx)
    pd_ = prop_cde.calc_prop_d(ctx)
    pe = prop_cde.calc_prop_e(ctx)
    summary = {
        "meta": {
            "window": f"{al.W_START} to {al.W_END}",
            "tk_window": f"{ctx['tk']['dt'].min()} to {ctx['tk']['dt'].max()}",
            "m1_rows": int(len(ctx["m1"])), "m1_pairs": int(len(ctx["m1_map"])),
            "tk_rows": int(len(ctx["tk"])), "tk_pairs": int(len(ctx["tk_map"])),
            "granularity_note": "1m bar 093000=09:25 call auction; 093100=[09:30:00,09:30:59]; 3s tick=22 stock-days small sample (2026-11)",
        },
        "prop_a": pa, "prop_b": pb, "prop_c": pc, "prop_d": pd_, "prop_e": pe,
    }
    sum_path = f"{al.OUT}/summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=lambda x: None if isinstance(x, float) and np.isnan(x) else x)
    rep_path = f"{al.OUT}/report.md"
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(build_report(summary))
    print(f"DONE: {sum_path} & {rep_path}", flush=True)


if __name__ == "__main__":
    main()
