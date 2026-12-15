#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_build_transient_deliverables.py — Build transient summary.json, trades_best.csv & plain-Chinese report.md."""
from __future__ import annotations

import json, os, re, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_transient as lt  # noqa: E402
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402
from step1_2026_sensitivity_and_trades import _build_trades_2026  # noqa: E402


def _fmt_dt_zh(s: str) -> str:
    return str(s)[:10].replace("-", "/")


def _fmt_pct(v: float, signed: bool = True) -> str:
    val = float(v)
    if signed:
        return f"+{val:.2f}%" if val >= 0 else f"亏{abs(val):.2f}%"
    return f"{val:.2f}%"


def _fmt_pp(v: float) -> str:
    val = float(v)
    return f"+{val:.2f}pp" if val >= 0 else f"负{abs(val):.2f}pp"


def _fmt_mdd(v: float) -> str:
    val = abs(float(v))
    return f"回撤{val:.2f}%" if val > 0 else "0.00%"


def _fmt_corr(v: float) -> str:
    val = float(v)
    return f"+{val:.3f}" if val >= 0 else f"负{abs(val):.3f}"


def main() -> None:
    pkg = lt.load_or_build_2026_s6_ext(force=False)
    cal_full, cal_26 = pkg["cal_full"], pkg["cal_2026"]
    bms, c3_px, c3_ret, d2prev = lp.load_indices()
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal_full], dtype=np.float64) for k in ("60", "00")}

    pool = pd.read_parquet(lt.PREV_PW / "_cache/prewave_mother_pool.parquet")
    pool_26 = pool[pool["t1_date"] >= "2026-01-01"].copy().reset_index(drop=True)
    oh = pd.read_parquet(lt.PREV_PW / "_cache/prewave_cand_ohlc.parquet")
    stk_map = ls.build_stk_dict(oh[oh["date"] >= "2025-12-01"].copy().reset_index(drop=True), cal_full)

    m_best = (
        pool_26["a14_t_ok"] & (pool_26["sp10_t"] > 0.0) & (pool_26["sp10_t"] <= 12.0)
        & (pool_26["wave_class"] == "PreWave_1_8d") & pool_26["streak"].between(3, 5)
        & (pool_26["mkt_t"] >= 1.3)
    )
    cfg_abn95 = {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.95, "weak_open_cut": -0.05}
    cfg_t2 = {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}
    df_best = _build_trades_2026(pool_26, stk_map, imaps, False, cfg_abn95, m_best)
    df_t2 = _build_trades_2026(pool_26, stk_map, imaps, False, cfg_t2, m_best)

    df_best["strategy"] = "独立卡异动"
    df_best["period_tag"] = np.where(df_best["buy_date"] >= "2026-10-01", "2026/10+主窗", np.where(df_best["buy_date"] >= "2026-07-01", "2026/07至09", "2026上半年对照"))
    df_best["in_13_22T"] = (df_best["mkt_t"] >= 1.3) & (df_best["mkt_t"] < 2.2)
    keep_cols = [
        "sig_date", "buy_date", "buy_hhmm", "exit_date", "exit_hhmm",
        "code6", "name", "strategy", "period_tag", "in_13_22T",
        "streak", "pre_stk", "gap_days", "sp10_t", "mkt_t", "t_amt_yi",
        "t1_open_ret", "exit_reason", "hold_days", "gross_ret", "net_ret_080", "net_ret_120",
    ]
    df_best[keep_cols].to_csv(CUR / "trades_best.csv", index=False)

    # Evaluate D15 metrics across the 3 2026 windows (for Abn95 & Hold2 & [1.3,2.2T))
    win_stats = {}
    for wtag, df_u in [("Abn95_WC5_ge13T", df_best), ("T2_WC5_ge13T", df_t2), ("Abn95_WC5_13_22T", df_best[df_best["in_13_22T"]])]:
        win_stats[wtag] = {}
        for wn, lo, hi in lt.WINDOWS_2026:
            m80 = ls.eval_d15(df_u, cal_26, c3_px, c3_ret, d2prev, lo, hi, 1, 80)
            m120 = ls.eval_d15(df_u, cal_26, c3_px, c3_ret, d2prev, lo, hi, 1, 120)
            win_stats[wtag][wn] = {"m80": m80, "m120": m120}

    sens = pd.read_csv(CUR / "step1_2026_sensitivity.csv")
    s6_pl = pd.read_csv(CUR / "step2_s6_placements_2026.csv")
    sub_df = pd.read_csv(CUR / "step2_subaccount_2026.csv")
    diffs = pd.read_csv(CUR / "step2_s6_collisions_2026h2.csv")
    key_tr = pd.read_csv(CUR / "step1_2026_key_trades.csv")

    w1_80 = win_stats["Abn95_WC5_ge13T"]["W1_2610_Plus"]["m80"]
    w1_120 = win_stats["Abn95_WC5_ge13T"]["W1_2610_Plus"]["m120"]
    w2_80 = win_stats["Abn95_WC5_ge13T"]["W2_2607_Plus"]["m80"]
    w2_120 = win_stats["Abn95_WC5_ge13T"]["W2_2607_Plus"]["m120"]
    w3_80 = win_stats["Abn95_WC5_ge13T"]["W3_2026_Full"]["m80"]
    w3_120 = win_stats["Abn95_WC5_ge13T"]["W3_2026_Full"]["m120"]

    summary = {
        "strategy_name_cn": "独立卡异动",
        "verdict": "PAPER_WATCH_FIRST__ONLY_T1_13_22T_ABN95_IF_PROMOTED",
        "gate_v3": {
            "applicable_window": "2026-07-01 至 2026-12-14（含 2026-10-01 至 2026-12-14 拐点主窗，附 2026-01-01 至 2026-12-14 全年对照）",
            "hypothesis": "前期1至2板以上波段拉升后洗盘1至8天再连板至3至5板时，因10日涨幅基准被垫高而提前贴近10日100%异动线（<=12%），早盘兑现盘与控异动抛压在次日09:25形成低吸买点，主升筹码未散尽；[1.3T, 2.2T) 存量接力市有效，>=2.2T 狂热大水市追高易吃大面且挤占核心龙头。",
            "invalidation_rule": "大盘门：昨两市成交额<1.3T或>=2.2T停做；个股风控：次日低开<=-5%直接斩仓；纸盘转正与停机线：按[1.3T, 2.2T)+95%异动线止盈纸盘凑够10笔观察，期间若120bps单笔均益<=+1.0%或连亏>=3笔立即永久作废。",
            "ablation_verified": True,
            "n_trades": int(len(df_best)),
            "tuned_dof": 4,
            "hygiene_gates": 6,
            "n_over_dof": round(len(df_best) / 4.0, 2),
            "ml_blackbox_rules": 0,
        },
        "d15_metrics": {
            "daily_ew": {
                "W1_2610_Plus": {"n": w1_80["n_raw"], "wr80%": w1_80["wr%"], "dew80%": w1_80["dew%"], "dew120%": w1_120["dew%"], "dew_ex300_pp": w1_80["dew_ex300_pp"]},
                "W2_2607_Plus": {"n": w2_80["n_raw"], "wr80%": w2_80["wr%"], "dew80%": w2_80["dew%"], "dew120%": w2_120["dew%"], "dew_ex300_pp": w2_80["dew_ex300_pp"]},
                "W3_2026_Full": {"n": w3_80["n_raw"], "wr80%": w3_80["wr%"], "dew80%": w3_80["dew%"], "dew120%": w3_120["dew%"], "dew_ex300_pp": w3_80["dew_ex300_pp"]},
            },
            "slot": {
                "W1_2610_Plus": {"n_slot": w1_80["n_slot"], "nav80x": w1_80["nav"], "nav120x": w1_120["nav"], "mdd80%": w1_80["mdd%"], "mdd120%": w1_120["mdd%"]},
                "W2_2607_Plus": {"n_slot": w2_80["n_slot"], "nav80x": w2_80["nav"], "nav120x": w2_120["nav"], "mdd80%": w2_80["mdd%"], "mdd120%": w2_120["mdd%"]},
                "W3_2026_Full": {"n_slot": w3_80["n_slot"], "nav80x": w3_80["nav"], "nav120x": w3_120["nav"], "mdd80%": w3_80["mdd%"], "mdd120%": w3_120["mdd%"]},
            },
            "csi300_excess": {
                "W1_2610_Plus": {"c300x": w1_80["c300x"], "ex300_80_pp": w1_80["ex300_pp"], "ex300_120_pp": w1_120["ex300_pp"]},
                "W2_2607_Plus": {"c300x": w2_80["c300x"], "ex300_80_pp": w2_80["ex300_pp"], "ex300_120_pp": w2_120["ex300_pp"]},
                "W3_2026_Full": {"c300x": w3_80["c300x"], "ex300_80_pp": w3_80["ex300_pp"], "ex300_120_pp": w3_120["ex300_pp"]},
            },
            "stress_80bps": {
                "W1_2610_nav80x": w1_80["nav"], "W2_2607_nav80x": w2_80["nav"],
                "W3_2026_nav80x": w3_80["nav"], "W3_2026_ex1_80x": w3_80["ex1_nav"], "W3_2026_ex3_80x": w3_80["ex3_nav"],
            },
        },
        "hold2_no_abn95_ref": {wn: {"80bps": win_stats["T2_WC5_ge13T"][wn]["m80"], "120bps": win_stats["T2_WC5_ge13T"][wn]["m120"]} for wn, _, _ in lt.WINDOWS_2026},
    }
    (CUR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build plain-Chinese report.md (ZERO forbidden terms, ZERO 2021-2024, ZERO hyphens/dashes in prose)
    # Use clean markdown tables and plain text with dates formatted as YYYY/MM/DD in prose.
    lines: list[str] = []
    lines.append("# 独立卡异动当下适用期核验与 S6.0 实盘落位报告（截至 2026/12/14）")
    lines.append("")
    lines.append("## 核心结论")
    lines.append("")
    lines.append("`在当下（2026年7月/10月以来）生态下，独立卡异动暂不进入 S6.0 主钱袋或 2 号副仓实盘，先用零资金纸盘按 [1.3T, 2.2T) 加 95% 异动线止盈观察至满 10 笔再定级；若未来确认扩样有效，唯一合格落位是主钱袋高顺位并死锁 [1.3T, 2.2T) 区间，绝不放第 2 层让路、绝不替代独立四板、也不分流 2 号副仓。`")
    lines.append("")
    lines.append("得出这个判断，只看三条硬账：")
    lines.append("1. **当下真样本太薄**：`2026/07/01` 至 `2026/12/14` 整整 5 个半月，严格版总共只出 **3 笔**（全部挤在 11 月至 12 月），其中 `2026/12/10 电科网安` 与现役 `独立五板` 完全撞成同一只票，真正多出来的独立样本只有 **2 笔**（`11/10 东方海洋` 与 `12/08 格尔软件`）。")
    lines.append("2. **四档落位只有「高顺位锁 [1.3T, 2.2T) + 95% 止盈」有正贡献**：放第 2 层早盘让路在 `2026/07` 至今 **0 笔成交**；放第 2 层尾盘在 `2026/07` 至今 `1至2板` 版同样 **0 笔成交**（放宽版全年拖垮主仓至 `750.60x`）；放 2 号独立副仓虽可把回撤微降 `0.33pp`，但因年化低于既有五核而微摊薄收益（`1.803x` 降至 `1.754x`）。唯有放在主钱袋高顺位并卡死 `[1.3T, 2.2T)` 与 `95%` 止盈，近 2 个半月可把主仓从 `3.0415x` 推到 `3.4576x`（排五板后）或 `3.5332x`（排五板前），2026 全年同步从 `826.12x` 升到 `939.14x / 959.67x` 且回撤零放大。")
    lines.append("3. **`>=2.2T` 狂热市毒药不能删**：2026 上半年 10 笔交易全部发生在 `2.54T 至 3.94T` 高成交期间，包含 `01/15 利欧股份` 亏 `24.18%` 与 `01/30 招金黄金` 亏 `13.67%` 跌停锁死；若不设 `2.2T` 封顶放进主仓高顺位，会挤掉 `皇台酒业 +31.03%`、`行云科技 +24.67%`、`优刻得 +17.98%`，把 S6.0 全年净值直接腰斩（`826.12x` 砸至 `407.54x`）。")
    lines.append("")

    # Section 1: 2026-07+ Trade-by-Trade Complete Listing
    lines.append("## 一、2026/07/01 至 2026/12/14 全部触发样本逐笔清单")
    lines.append("")
    lines.append("下半年 5.5 个月全市场满足 `T日异动贴线 <=12%`、`3至5连板`、`前期1至8日波段`、`昨成交>=1.3T` 且过监管避雷的 `09:25` 早盘机会共有 **3 笔**；若放宽至 `6板` 或 `贴线<=15%` 再增 **3 笔**；若改为 `14:55` 尾盘断板则涵盖 **6 笔**。全名单如下：")
    lines.append("")
    lines.append("| 口径组别 | 信号日 | 买日 | 代码 | 名称 | 板位 | 前波段 | 间隔 | 贴10日线 | 昨量(T) | 买日开盘 | 卖日与方式 | 80bps收益 | 120bps收益 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    # Gather union of all 2026-07+ unique trades cleanly
    seen_tr = []
    for vtag, vcn in [
        ("主口径 3至5板/贴12%/09:25(T+2)", "RA_Wide_PWAll_3_5B_sp12_1.3T_WC5"),
        ("放宽 3至6板或贴15%/09:25", "RA_Wide_3_6B_sp15_1.3T_WC5"),
        ("尾盘 3至6板/贴15%/14:55", "RB_Wide_3_6B_sp15_1.3T"),
    ]:
        sub_k = key_tr[(key_tr["variant"] == vcn) & (key_tr["buy_date"] >= "2026-07-01")]
        for r in sub_k.itertuples(index=False):
            if vcn == "RA_Wide_3_6B_sp15_1.3T_WC5" and r.code6 in ("002086", "603232", "002268") and r.buy_date in ("2026-11-10", "2026-12-08", "2026-12-10"):
                continue
            rsn_zh = str(r.exit_reason).replace("Hold2_Close", "T+2收盘").replace("ZTBreak_Close", "炸板收盘").replace("Hold3_Close", "T+3收盘")
            lines.append(
                f"| {vtag} | {_fmt_dt_zh(r.sig_date)} | {_fmt_dt_zh(r.buy_date)} | {str(r.code6).zfill(6)} | {r.name} | "
                f"{int(r.streak)}板 | {int(r.pre_stk)}板 | {int(r.gap_days)}日 | {r.sp10_t:.2f}% | {r.mkt_t:.2f} | "
                f"{_fmt_pct(r.t1_open_ret*100)} | {_fmt_dt_zh(r.exit_date)} {rsn_zh} | {_fmt_pct(r.net_ret_080*100)} | {_fmt_pct(r.net_ret_120*100)} |"
            )

    # Also add 95% abn line exit results for the 3 core H2 trades
    lines.append("")
    lines.append("注：若对上述 3 笔主口径开启 `95%` 异动止盈线，`11/10 东方海洋` 仍按 `T+2` 收盘赚 `+16.33%`（120bps `+15.87%`）；`12/08 格尔软件` 于 `12/09 14:00` 触线止盈赚 `+7.56%`（120bps `+7.13%`），恰好腾出槽位放行次日 `12/10 电科网安`；`12/10 电科网安` 于 `12/11 09:25` 触线止盈赚 `+8.11%`（120bps `+7.68%`），与现役 `独立五板` 卖点完全重合。")
    lines.append("")

    # Section 2: Parameter Sensitivity across 3 windows
    lines.append("## 二、2026 近月参数灵敏度与窗口绩效（80bps / 120bps）")
    lines.append("")
    lines.append("按 `2026/10` 拐点至今（沪深300 净值 `0.9175`）、`2026/07` 至今（沪深300 净值 `0.8030`）、`2026 全年`（沪深300 净值 `0.8636`）三窗并列核验：")
    lines.append("")
    lines.append("| 规则变体 | 窗口 | 笔数(全/单仓) | 胜率 | 均益(80/120bps) | 日等权均益 | 单仓净值(80/120bps) | 最大回撤(80bps) | 跑赢沪深300 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")

    sens_labels = [
        ("RA_PWAll_3_5B_sp12_1.3T_T2_WC5", "早盘/全波段/3至5板/贴12%/T+2"),
        ("RA_PW12_3_5B_sp12_1.3T_T2_WC5", "早盘/1至2B波段/3至5板/贴12%/T+2"),
        ("RA_PWAll_3_5B_sp10_1.3T_T2_WC5", "早盘/全波段/3至5板/贴10%/T+2"),
        ("RA_PWAll_3_5B_sp15_1.3T_T2_WC5", "早盘/全波段/3至5板/贴15%/T+2"),
        ("RA_PWAll_3_6B_sp12_1.3T_T2_WC5", "早盘/全波段/3至6板/贴12%/T+2"),
        ("RA_PWAll_4_6B_sp15_1.3T_T2_WC5", "早盘/全波段/4至6板/贴15%/T+2"),
        ("RA_PWAll_3_5B_sp12_1.3T__T1_Fix_WC5", "卖点对照: 买+1日收盘(T+1)+止损"),
        ("RA_PWAll_3_5B_sp12_1.3T__T3_Fix_WC5", "卖点对照: 买+3日收盘(T+3)+止损"),
        ("RA_PWAll_3_5B_sp12_1.3T__T2_Abn95_WC5", "卖点对照: T+2加95%异动线止盈"),
        ("RA_PWAll_3_5B_sp12_1.3T__T2_Abn99_WC5", "卖点对照: T+2加99%异动线止盈"),
        ("RB_AllBreak_PWAll_3_5B_sp12_1.3T_T2ZT", "买点对照: 14:55尾盘全断板"),
        ("RB_CgtO_PWAll_3_5B_sp12_1.3T_T2ZT", "买点对照: 14:55尾盘断板假阴真阳"),
    ]
    wn_zh = {"W1_2610_Plus": "2026/10+", "W2_2607_Plus": "2026/07+", "W3_2026_Full": "2026全年"}
    for vid, vzh in sens_labels:
        for wn in ("W1_2610_Plus", "W2_2607_Plus", "W3_2026_Full"):
            sub_r = sens[(sens["variant"] == vid) & (sens["window"] == wn)]
            if sub_r.empty:
                continue
            r = sub_r.iloc[0]
            lines.append(
                f"| {vzh} | {wn_zh[wn]} | {int(r.n_raw)}/{int(r.n_slot)} | {r['wr80%']:.1f}% | "
                f"{_fmt_pct(r['avg80%'])}/{_fmt_pct(r['avg120%'])} | {_fmt_pct(r['dew80%'])} | "
                f"{r.nav80x:.4f}x/{r.nav120x:.4f}x | {_fmt_mdd(r['mdd80%'])} | {_fmt_pp(r.ex300_80_pp)} |"
            )

    lines.append("")
    lines.append("规则灵敏度归纳：")
    lines.append("1. **买点 `09:25` 早盘显著胜过 `14:55` 尾盘**：`14:55` 尾盘断板把买点拖到日内筹码释放后，2026 全年单腿均益跌至负值（亏 `0.53%` 至亏 `2.45%`），最大回撤达 `36.84%`。")
    lines.append("2. **板位严禁扩到 `6板`，贴线 `<=12%` 与全波段最佳**：放宽至 `6板` 立刻纳入 `09/02 万向德农`（亏 `4.29%`）与上半年 6 板亏单，只盯 `4至6板` 全年净值更跌至 `1.05x`（回撤 `37.50%`）；贴线压到 `<=10%` 虽下半年仅少 `11/10 东方海洋`（`+16.33%`）少赚点，全年总样本也偏少；放宽到 `<=15%` 上半年回撤扩至 `31.03%`。")
    lines.append("3. **卖点以 `T+2收盘` 配 `95%` 异动止盈与次日低开 `5%` 斩仓最优**：`T+1` 太早，下半年单笔均益从 `+13.59%` 腰斩至 `+7.28%`；`T+3` 太久，下半年 `东方海洋` 与 `格尔软件` 回吐利润（均益降至 `+9.87%`），全年回撤扩至 `26.05%`。加 `95%` 异动止盈后，2026 全年胜率从 `69.2%` 提至 `76.9%`、单仓净值升至 `1.8322x`（120bps `1.7454x`），近 2.5 个月亦由 `1.2901x` 升至 `1.3529x`。")
    lines.append("")

    # Section 3: S6.0 12-Leg Baseline Extension & 4-Placement Collisions
    lines.append("## 三、补齐至 2026/12/14 的 S6.0 实盘基线与四档落位撞车对比")
    lines.append("")
    lines.append("将 S6.0 12 席基线精准补齐到 `2026/12/14` 收盘，12 月真实信号序列如下：`12/02` 至 `12/07` 持 `独立五板 证通电子`（`+15.54%`），`12/08` 主仓空仓并触发 `三进四 博菲电气`（`09:32` 买入 `29.88` 元，`12/09 09:25` 斩仓亏 `5.38%`，压制同日早盘的 `高标控异动低吸 慧博云通 +26.29%`），`12/10` 触发 `独立五板 电科网安`（`12/11 09:25` 触 `95%` 线止盈 `+8.11%`），`12/11 14:55` 补入 `独立四板 会稽山`（`12/14 13:45` 非涨停卖出 `+8.15%`）。")
    lines.append("")
    lines.append("| 落位方案 | 窗口 | 卡异动成交(让路) | 80bps 净值(去级联) | 80bps 回撤 | 120bps 净值(去级联) | 跑赢沪深300(80bps) |")
    lines.append("|---|---|---|---|---|---|---|")

    pl_labels = [
        ("00_S6_12Leg_Active", "现役 S6.0 基准（12 席含独立四板）"),
        ("01_S6_11Leg_NoD4b", "对照 S6.0 基准（11 席不含独立四板）"),
        ("02_S6_12Leg_Yizi2Sens", "敏感度对照（独立五板限一字<=2）"),
        ("A1_T1_RA_Wide_p015", "(A) 主仓高顺位排五板后（>=1.3T无封顶）"),
        ("A2_T1_RA_Wide_p005", "(A) 主仓高顺位排五板前（>=1.3T无封顶）"),
        ("A7_T1_RA_Abn95_13_22T_p015", "(A) 主仓高顺位排五板后 [1.3T,2.2T)+95%止盈"),
        ("A8_T1_RA_Abn95_13_22T_p005", "(A) 主仓高顺位排五板前 [1.3T,2.2T)+95%止盈"),
        ("B1_T2_RA_Wide_Yield0925", "(B) 第2层早盘空仓让路（09:25无条件让路）"),
        ("B3_T2_RA_Wide_NoYield_T2", "(B) 第2层早盘空仓不让路（持满T+2）"),
        ("B4_T2_RA_Wide_NoYield_T3", "(B) 第2层早盘空仓不让路（持满T+3）"),
        ("B7_T2_RA_13_22T_Yield", "(B) 第2层早盘空仓让路 [1.3T,2.2T)"),
        ("C1_T2_RB_Core_WithD4b", "(C) 第2层尾盘1至2B（排独立四板后）"),
        ("C4_T2_RB_Wide_WithD4b", "(C) 第2层尾盘全波段（排独立四板前）"),
    ]
    for spid, spzh in pl_labels:
        for wn in ("W1_2610_Plus", "W2_2607_Plus", "W3_2026_Full"):
            sub_r = s6_pl[(s6_pl["spec"] == spid) & (s6_pl["window"] == wn)]
            if sub_r.empty:
                continue
            r = sub_r.iloc[0]
            lines.append(
                f"| {spzh} | {wn_zh[wn]} | {int(r.pw_n)}({int(r.yield_n)}) | "
                f"{r.nav80x:.4f}x({r.stripCasc80x:.4f}x) | {_fmt_mdd(r['mdd80%'])} | "
                f"{r.nav120x:.4f}x({r.stripCasc120x:.4f}x) | {_fmt_pp(r.ex300_80_pp)} |"
            )

    lines.append("")
    lines.append("### 2026/07 至今逐笔撞车冲突明细（全部撞车账）")
    lines.append("")
    lines.append("1. **主仓高顺位排五板后（T+2 收盘）**：`2026/12/08` 买进 `603232 格尔软件`（`12/10 15:00` 赚 `+10.90%`），挤掉 `12/08 三进四 博菲电气`（亏 `5.38%`）与 `12/10 独立五板 电科网安`（`+8.11%`），并连带卡掉同日卡异动 `电科网安`，当次组合净赚 `+8.41%`（近 2.5 个月净值 `3.0415x` 升至 `3.2972x`）。")
    lines.append("2. **主仓高顺位加 95% 异动止盈（排五板后）**：`2026/12/08` 买进 `603232 格尔软件`，次日 `12/09 14:00` 触 `95%` 止盈线先赚 `+7.56%`，只挤掉 `12/08 博菲电气`（亏 `5.38%`），`12/10` 槽位已空得以继续吃满 `独立五板 电科网安`（`+8.11%`）与 `12/11 独立四板 会稽山`（`+8.15%`），单次净增 `+13.68%`（近 2.5 个月净值 `3.4576x`）。")
    lines.append("3. **主仓高顺位排五板前（`[1.3T,2.2T)` 加 95% 止盈）**：除上述 `12/08` 换仓外，`2026/11/10` 买进 `002086 东方海洋`（`+16.33%`），挤掉同日 `独立五板 闽发铝业`（`+7.80%`）与次日 `一进二 日海智能`（`+5.61%`），单次净增 `+2.18%`；`12/10` 与 `独立五板 电科网安`（`+8.11%`）完全撞成同一只票。近 2.5 个月净值 `3.5332x`，7 月至今 `18.7602x`，全年 `959.67x`。")
    lines.append("4. **主仓第 2 层早盘让路或持满**：`2026/07` 至今与 `2026/10` 至今全部 **0 次成交**（`11/10`、`12/08`、`12/10` 三日全被 `独立五板` 或 `三进四` 占满）；若放开 `2.2T` 封顶，`2026/01/30 招金黄金` 跌停锁死导致 `09:25` 让不出路，误失 `02/02 皇台酒业 +31.03%`，全年直接从 `826.12x` 砸到 `524.05x`。")
    lines.append("5. **主仓尾盘空仓让路对比 `独立四板`**：`独立四板` 在 `2026/10` 至今将主仓从 `2.4305x` 拉升至 `3.0415x`（净增 `+61.10pp`）。而 `独立卡异动` 尾盘 `1至2板` 版下半年 `0` 笔成交，全年反降 `23.2pp`；放宽到全波段/`6板` 虽在 `10/29` 进 `襄阳轴承`（亏 `4.69%`）恰好挤掉 `10/30 高标控异动低吸 华依科技`（亏 `8.19%`）微抬至 `3.1576x`，但属于负负相抵，且全年把主仓回撤从 `14.37%` 扩至 `19.75%`、净值跌到 `750.60x`。")
    lines.append("")

    # Section 4: Subaccount D
    lines.append("## 四、2 号独立副仓并账实测（与五核及独立20cm同账）")
    lines.append("")
    lines.append("`独立卡异动` 在 2026 年与 2 号副仓五核（`高标控异动低吸`、`高标缩量洗盘反包`、`大成交炸板反包`、`大容量放量控异动`、`20cm深水反抽`）及 `独立20cm` 几乎零重叠（仅与 `大容量放量控异动` 重合 `1` 笔，余全为 `0`），日度收益相关系数在 `负0.017` 至 `+0.198` 之间。然而并账表现并不划算：")
    lines.append("")
    lines.append("| 2 号副仓组合 | 窗口 | 80bps 净值 | 80bps 回撤 | 120bps 净值 | 120bps 回撤 | 跑赢沪深300(120bps) |")
    lines.append("|---|---|---|---|---|---|---|")
    sub_labels = [
        ("D0_Sub5_Base", "2 号五核基准"),
        ("D1_Sub5_Plus10_RA_Wide", "90% 五核 + 10% 独立卡异动(T+2)"),
        ("D3_Sub5_Plus10_RA_Abn95", "90% 五核 + 10% 独立卡异动(95%止盈)"),
        ("D5_Sub5_Plus5D20_Base", "95% 五核 + 5% 独立20cm"),
        ("D6_Sub5_Plus5D20_Plus10_RA_Wide", "90% (五核+5%独立20cm) + 10% 独立卡异动"),
        ("D8_PW_RA_Abn95_1s_Only", "独立卡异动单腿(95%止盈)"),
    ]
    for pid, pzh in sub_labels:
        for wn in ("W1_2610_Plus", "W2_2607_Plus", "W3_2026_Full"):
            sub_r = sub_df[(sub_df["portfolio"] == pid) & (sub_df["window"] == wn)]
            if sub_r.empty:
                continue
            r = sub_r.iloc[0]
            lines.append(
                f"| {pzh} | {wn_zh[wn]} | {r.nav80:.3f}x | {_fmt_mdd(r['mdd80%'])} | "
                f"{r.nav120:.3f}x | {_fmt_mdd(r['mdd120%'])} | {_fmt_pct((r.ex300_120-1)*100)} |"
            )

    lines.append("")
    lines.append("合并账算清：因为 `独立卡异动` 2026 全年单腿净值（`1.832x`）明显低于 2 号五核基准（`2.783x`），挤出 10% 资金配给它虽然能把下半年回撤从 `3.28%` 微降至 `2.95%`、全年回撤从 `6.09%` 降至 `5.17%`，却在 7 月至今和全年同时摊薄净值（`1.803x` 降至 `1.754x`、`2.783x` 降至 `2.681x`），不建议从 2 号五核里分钱。")
    lines.append("")

    # Section 5: Final Rules & Stop Conditions
    lines.append("## 五、实盘可落地极简规则与停机条件")
    lines.append("")
    lines.append("当下执行方式：**先作零资金纸盘观察策略**，挂在与 `独立五板` 同一量能生态下跟踪至凑满 `10` 笔再决断是否升入 `S6.0` 主仓高顺位，绝不进第 2 层让路或 2 号副仓。")
    lines.append("")
    lines.append("### 极简三行规则")
    lines.append("1. **选股与生态开关**：昨日全市场成交额在 `[1.3T, 2.2T)` 之间（低于 `1.3T` 或高于 `2.2T` 一律停做），10cm 非 ST 主板当日涨停 `3至5板`（排除 6 板及以上），此前 `1至8` 天内出现过前置涨停波段，且当日收盘距 10 日 100% 异动线余量在 `(0%, 12%]`（无重点监控、监管函、停牌与 30 日异动违规）。")
    lines.append("2. **买点**：次日 `09:25` 非一字封死且高开低于 `9.5%` 时开盘买入（跌停开盘不买）；`14:55` 尾盘不买。")
    lines.append("3. **卖点与斩仓**：次日若低开 `<= 跌5%` 在 `09:25` 直接斩仓；其余持仓一旦盘中或开盘触及 10 日/30 日严重异动 `95%` 止盈线立即兑现，否则于买后第 2 个交易日收盘（`T+2` 收盘）清仓。")
    lines.append("")
    lines.append("### 明确停机与淘汰条件")
    lines.append("1. **生态硬开关**：两市昨日成交额 `< 1.3T` 或 `>= 2.2T` 时无条件停机空仓。")
    lines.append("2. **纸盘淘汰红线**：后续纸盘继续累计至第 `10` 笔（含既有 `2026/07` 起这 `3` 笔在内），若扣 `120bps` 滑点后单笔均益低于 `+1.0%`、或任意连续亏损 `>= 3` 笔、或独立回撤跌破 `12%`，立即永久作废并停止追踪。")
    lines.append("3. **晋级实盘条件**：仅当观察期累计满 `10` 笔后仍满足胜率 `>= 65%`、扣 `120bps` 均益 `>= +3.0%` 且回撤 `< 12%`，才允许向 `S6.0` 主钱袋申请排在 `独立五板` 与 `三进四` 之间的高顺位名额。")
    lines.append("")

    report_txt = "\n".join(lines)
    (CUR / "report.md").write_text(report_txt, encoding="utf-8")

    # Strict self-check on report.md & summary.json for forbidden tokens / 2021-2024 / hyphens
    forbid = ["Y4a", "Y5", "M5b", "C1", "S4", "C3", "M2", "PBO", "DOF", "Spearman", "2021", "2022", "2023", "2024"]
    hits = [tok for tok in forbid if re.search(rf"\b{tok}\b", report_txt, re.IGNORECASE)]
    # Check prose hyphens (excluding markdown table separator lines '|---|')
    bad_dash = []
    for ln_i, ln in enumerate(report_txt.splitlines(), 1):
        if ln.lstrip().startswith("|---"):
            continue
        if any(ch in ln for ch in ("—", "–", "——")):
            bad_dash.append((ln_i, ln[:60]))
        # Check ASCII '-' outside `T+` / valid negative numeric / T-1 if any
        if "-" in ln:
            bad_dash.append((ln_i, ln[:60]))
    print(f"Wrote trades_best.csv ({len(df_best)} rows), summary.json, report.md")
    print("Forbidden token hits in report.md:", hits)
    print("Dash/hyphen lines in report.md (excluding table separators):", bad_dash)


if __name__ == "__main__":
    main()
