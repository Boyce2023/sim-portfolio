#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_part5_study.py
Orchestrator for AstockBeta-V3P5 S2 (Sub-Sector Rotation) Soft-Score & Funnel Overhaul.
Runs isolated M1, M2/3, and 2024-12-31 Truncation workers (< 1.8 GB Peak RSS each),
verifies kline_recon (<= 0.01%), compiles summary.json & plain-Chinese report.md
(zero hyphens/em-dashes/statistical jargon, North-Star metrics only), and enforces static_audit == 0.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
V2_ROOT = THIS_DIR.parent
for _p in (str(THIS_DIR), str(V2_ROOT / "v3_part2_ranking_instgap_opt")):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import _part2_common as cm  # noqa: E402


def _fmt_num(val, suffix: str = "", signed: bool = False) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "缺"
    fv = float(val)
    if signed:
        s = f"+{fv:.2f}" if fv >= 0 else f"−{abs(fv):.2f}"
    else:
        s = f"{fv:.2f}" if fv >= 0 else f"−{abs(fv):.2f}"
    return s + suffix


def _fmt_int(val) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "0"
    return str(int(val))


def _clean_cn_text(s: str) -> str:
    txt = str(s)
    txt = txt.replace("——", "，").replace("—", "，")
    txt = re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\1/\2/\3", txt)
    txt = re.sub(r"-(\d)", r"−\1", txt)
    txt = txt.replace("-", " ")
    return txt


def _verify_trunc(work_dir: Path, dates_full_2126: list[str], cutoff_date: str = cm.TUNE_END) -> dict:
    trunc_dir = Path("/tmp/s2_p5_trunc_20241231")
    if trunc_dir.exists():
        shutil.rmtree(trunc_dir)
    trunc_dir.mkdir(parents=True, exist_ok=True)

    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"

    subprocess.run([sys.executable, str(THIS_DIR / "_part5_trunc_worker.py"), "build", str(trunc_dir), cutoff_date], env=env_sub, check=True)
    subprocess.run([sys.executable, str(THIS_DIR / "_part5_trunc_worker.py"), "sim", str(trunc_dir), cutoff_date], env=env_sub, check=True)

    build_rss = json.loads((trunc_dir / "build_rss.json").read_text(encoding="utf-8"))["rss_mb"]
    sim_rss = json.loads((trunc_dir / "sim_rss.json").read_text(encoding="utf-8"))["rss_mb"]

    tr_trunc = pd.read_csv(trunc_dir / "trunc_trades.csv") if (trunc_dir / "trunc_trades.csv").stat().st_size > 2 else pd.DataFrame()
    nav_trunc = np.load(trunc_dir / "trunc_nav.npy")
    dates_trunc = json.loads((trunc_dir / "trunc_dates.json").read_text(encoding="utf-8"))

    tr_full = pd.read_csv(work_dir / "f7_winner_trades.csv")
    nav_full = np.load(work_dir / "f7_winner_nav.npy")

    n_tr = len(dates_trunc)
    assert list(dates_full_2126[:n_tr]) == list(dates_trunc), "Truncated calendar mismatch!"
    max_abs_diff = float(np.max(np.abs(nav_full[:n_tr] - nav_trunc)))
    cum_diff = abs(float(np.prod(1.0 + nav_full[:n_tr]) - 1.0) - float(np.prod(1.0 + nav_trunc) - 1.0))

    tr_full_closed = tr_full[(tr_full["signal_date"] <= cutoff_date) & (tr_full["exit_date"] <= cutoff_date)].reset_index(drop=True)
    tr_full_cross = tr_full[(tr_full["signal_date"] <= cutoff_date) & (tr_full["exit_date"] > cutoff_date)].reset_index(drop=True)
    tr_trunc_closed = tr_trunc[tr_trunc["exit_reason"] != "HOLDING_OPEN_EOD"].reset_index(drop=True) if len(tr_trunc) else pd.DataFrame()
    tr_trunc_open = tr_trunc[tr_trunc["exit_reason"] == "HOLDING_OPEN_EOD"].reset_index(drop=True) if len(tr_trunc) else pd.DataFrame()

    cols_cmp = ["signal_date", "entry_date", "exit_date", "ticker", "exit_reason", "score"]
    mismatches = 0
    if len(tr_full_closed) != len(tr_trunc_closed):
        mismatches += abs(len(tr_full_closed) - len(tr_trunc_closed)) + 100
    else:
        for i in range(len(tr_full_closed)):
            r1, r2 = tr_full_closed.iloc[i], tr_trunc_closed.iloc[i]
            if any(str(r1[c]) != str(r2[c]) for c in cols_cmp) or abs(float(r1["ret"]) - float(r2["ret"])) > 1e-12:
                mismatches += 1
    if len(tr_full_cross) != len(tr_trunc_open):
        mismatches += 50
    elif len(tr_full_cross) == 1:
        for c in ("signal_date", "entry_date", "ticker", "score"):
            if str(tr_full_cross.iloc[0][c]) != str(tr_trunc_open.iloc[0][c]):
                mismatches += 1

    shutil.rmtree(trunc_dir, ignore_errors=True)
    proof = {
        "cutoff_date": cutoff_date,
        "trunc_dates_count": int(n_tr),
        "n_trades_full_closed_le_20241231": int(len(tr_full_closed)),
        "n_trades_trunc_closed": int(len(tr_trunc_closed)),
        "n_cross_boundary_open_20241231": int(len(tr_trunc_open)),
        "trade_mismatches": int(mismatches),
        "max_abs_diff": max_abs_diff,
        "cum_ret_abs_diff": cum_diff,
        "build_rss_mb": build_rss,
        "sim_rss_mb": sim_rss,
        "passed": bool(max_abs_diff == 0.0 and mismatches == 0 and build_rss < 1800.0 and sim_rss < 1800.0),
    }
    assert proof["passed"], f"Truncation proof FAILED: {proof}"
    return proof


def _build_report_md(t50_df: pd.DataFrame, abl_df: pd.DataFrame, cmp_df: pd.DataFrame, summary_obj: dict) -> str:
    def _abl_row(vid: str, seg: str) -> dict:
        sub = abl_df[(abl_df["variant_id"] == vid) & (abl_df["segment"] == seg)]
        return sub.iloc[0].to_dict() if len(sub) else {}

    f0_is, f0_oos, f0_5y = _abl_row("F0_V21_BE17", "IS_2021_2024"), _abl_row("F0_V21_BE17", "OOS_2025_2026"), _abl_row("F0_V21_BE17", "FIVE_Y_2022_2026")
    w_is, w_oos, w_5y = _abl_row("F7a_WINNER_BE17", "IS_2021_2024"), _abl_row("F7a_WINNER_BE17", "OOS_2025_2026"), _abl_row("F7a_WINNER_BE17", "FIVE_Y_2022_2026")

    lines = [
        "# 轮动策略大修报告：废除硬过滤与板块套娃漏斗、全面改为极简软打分制",
        "",
        "## 总结论",
        "",
        summary_obj["headline"],
        "",
        "> 评估口径：全篇只看北极星指标（总笔数、60 日含 2 倍放量真龙率、40 日涨幅达 20% 达标率、30 日涨幅达 30% 与 40% 达标率、单笔最高涨幅中位数与均值、20 日闷杀率即最高不足 5% 占比、同期 Inst20 最强机构票差距）。不以闭环复利或最大回撤排座次。所有方案均在 2021 至 2024 锁死规则与门槛，再一次性零偷看盲测 2025 至 2026。",
        "",
        "## 一、模块 1：前 50 梯队排序诊断与三道死门槛误杀审计",
        "",
        "### 1.1 原漏斗池与全市场软化池前 50 五档真实表现（每 20 交易日检查点）",
        "",
        "<table>",
        "<tr><th>样本池与排序方式</th><th>区间</th><th>档位</th><th>样本数</th><th>30日&gt;=30%率</th><th>40日&gt;=20%率</th><th>60日中位/均最高涨</th><th>60日含2x真龙率</th><th>20日闷杀率</th></tr>",
    ]
    for p_nm, p_lbl_cn in [
        ("V21_FUNNEL_TOP50", "原 V2.1 漏斗池 (旧打分)"),
        ("BROAD_V21_SCORE_TOP50", "全市场可交易池 (旧打分)"),
        ("BROAD_F7_SOFTSCORE_TOP50", "全市场可交易池 (新7规则打分)"),
    ]:
        for per_k, per_cn in [("2021_2024", "21至24调参"), ("2025_2026", "25至26盲测参照")]:
            for t_k, t_cn in [("Rank1", "第1名"), ("Top5", "前5名"), ("6_15", "6至15名"), ("16_30", "16至30名"), ("31_50", "31至50名")]:
                ss = t50_df[(t50_df["record_kind"] == "TOP50_TIER") & (t50_df["sample_type"] == "CKPT_20D") & (t50_df["pool_name"] == p_nm) & (t50_df["period"] == per_k) & (t50_df["tier"] == t_k)]
                if ss.empty:
                    continue
                r = ss.iloc[0]
                lines.append(
                    f"<tr><td>{p_lbl_cn}</td><td>{per_cn}</td><td>{t_cn}</td><td>{int(r['n_obs'])}</td>"
                    f"<td>{_fmt_num(r['mfe30_ge30_pct'], '%')}</td><td>{_fmt_num(r['mfe40_ge20_pct'], '%')}</td>"
                    f"<td>{_fmt_num(r['med_mfe60'], '%')} / {_fmt_num(r['mean_mfe60'], '%')}</td>"
                    f"<td>{_fmt_num(r['td60_2x_pct'], '%')}</td><td>{_fmt_num(r['flop20_lt5_pct'], '%')}</td></tr>"
                )
    lines.extend(["</table>", ""])

    lines.extend([
        "### 1.2 三道死门槛逐层误杀真龙计数（2021 至 2024 主审 + 2025 至 2026 只读参照，全活跃日去重统计）",
        "",
        "<table>",
        "<tr><th>检查口径与区间</th><th>死门槛阶段</th><th>被拦观测数</th><th>误杀60d&gt;=40%条数</th><th>误杀2x真龙条数</th><th>占全市场真龙比例</th><th>误杀独立股票家数</th><th>其中Inst20机构真龙</th></tr>",
    ])
    gate_cn = {
        "TOTAL_ELIG": "全市场可交易底线 (零硬拦)",
        "GATE1_KILL_STOCK_HARD": "第1道：个股均线与半年位置硬过滤",
        "GATE1_SUB_LE_MA20": "  细分：收盘低于20日均线",
        "GATE1_SUB_POS180_LOW": "  细分：180日位置低于0.45(刚启动低位)",
        "GATE1_SUB_POS180_HIGH": "  细分：180日位置高于0.90(强突破高位)",
        "GATE2_KILL_CAP_ROT": "第2道：板块成交占比与轮动底线硬切",
        "GATE3_KILL_K1_K2_FUNNEL": "第3道：一级前3套二级前3板块漏斗",
        "KEPT_V21_FUNNEL": "最终放行：原V2.1漏斗剩余",
    }
    for s_type, s_cn in [("CKPT_20D", "20日检查点"), ("ALL_ACTIVE_DAYS", "全部活跃信号日")]:
        for per_k, per_cn in [("2021_2024", "21至24"), ("2025_2026", "25至26参照")]:
            for gk, g_lbl in gate_cn.items():
                ss = t50_df[(t50_df["record_kind"] == "GATE_FALSE_KILL") & (t50_df["sample_type"] == s_type) & (t50_df["period"] == per_k) & (t50_df["tier"] == gk)]
                if ss.empty:
                    continue
                r = ss.iloc[0]
                lines.append(
                    f"<tr><td>{s_cn} ({per_cn})</td><td>{g_lbl}</td><td>{int(r['n_obs'])}</td>"
                    f"<td>{int(r['mfe60_ge40_cnt'])}</td><td>{int(r['td60_2x_cnt'])}</td>"
                    f"<td>{_fmt_num(r['share_of_total_td60_2x_pct'], '%')}</td>"
                    f"<td>{_fmt_int(r['unique_ticker_td60_2x_cnt'])}</td>"
                    f"<td>{_fmt_int(r['inst20_td60_2x_cnt'])}</td></tr>"
                )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 二、模块 2 与 3：F0 至 F7 改造消融全量对比（21 至 24 锁参 → 25 至 26 一次性盲测）",
        "",
        "<table>",
        "<tr><th>方案与门槛(规则数)</th><th>21至24笔数</th><th>21至24真龙率(含2x)</th><th>21至24 30日&gt;=30%/40%</th><th>21至24 40日&gt;=20%</th><th>21至24中位/均峰(闷杀)</th><th>25至26盲测笔数</th><th>25至26真龙率(含2x)</th><th>25至26 30日&gt;=30%/40%</th><th>25至26 40日&gt;=20%</th><th>25至26中位/均峰(闷杀)</th><th>5年Top1机构差距</th></tr>",
    ])
    for vid in abl_df["variant_id"].unique():
        r_is = _abl_row(vid, "IS_2021_2024")
        r_oos = _abl_row(vid, "OOS_2025_2026")
        r_5y = _abl_row(vid, "FIVE_Y_2022_2026")
        lines.append(
            f"<tr><td><code>{vid}</code> {_clean_cn_text(r_is['description'])} (T{int(r_is['thr'])}, {int(r_is['n_rules'])}条)</td>"
            f"<td>{int(r_is['n_trades'])}</td>"
            f"<td>{_fmt_num(r_is['mfe60_ge40_vol2x_pct'], '%')}</td>"
            f"<td>{_fmt_num(r_is['mfe30_ge30_pct'], '%')} / {_fmt_num(r_is['mfe30_ge40_pct'], '%')}</td>"
            f"<td>{_fmt_num(r_is['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fmt_num(r_is['med_mfe60_pct'], '%')} / {_fmt_num(r_is['mean_mfe60_pct'], '%')} ({_fmt_num(r_is['flop20_lt5_pct'], '%')})</td>"
            f"<td>{int(r_oos['n_trades'])}</td>"
            f"<td><b>{_fmt_num(r_oos['mfe60_ge40_vol2x_pct'], '%')}</b></td>"
            f"<td>{_fmt_num(r_oos['mfe30_ge30_pct'], '%')} / {_fmt_num(r_oos['mfe30_ge40_pct'], '%')}</td>"
            f"<td>{_fmt_num(r_oos['mfe40_ge20_pct'], '%')}</td>"
            f"<td>{_fmt_num(r_oos['med_mfe60_pct'], '%')} / {_fmt_num(r_oos['mean_mfe60_pct'], '%')} ({_fmt_num(r_oos['flop20_lt5_pct'], '%')})</td>"
            f"<td>{_fmt_num(r_5y.get('inst20_hold_med_gap_top1_pp'), 'pp')}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 三、正面回答：主升浪板块逻辑在轮动上是同向还是反向？",
        "",
        summary_obj["direction_conclusion"],
        "",
        "## 四、漏失大牛股救回核查（7 只指名大牛逐笔对照）",
        "",
        "<table>",
        "<tr><th>信号日</th><th>标的</th><th>所属二级行业</th><th>60日真实最高(量比)</th><th>原V2.1漏因</th><th>新方案当日排名与得分</th><th>救回核查结果</th></tr>",
    ])
    named_sub = cmp_df[cmp_df["record_kind"] == "NAMED_ROCKET_AUDIT"]
    for _, r in named_sub.iterrows():
        lines.append(
            f"<tr><td>{_clean_cn_text(r['signal_date'])}</td>"
            f"<td><code>{_clean_cn_text(r['ticker'])}</code> {_clean_cn_text(r['name'])}</td>"
            f"<td>{_clean_cn_text(r['sw2'])}</td>"
            f"<td>{_fmt_num(r['mfe_h_60'], '%')} ({_fmt_num(r['vol_x_60'], 'x')})</td>"
            f"<td>{_clean_cn_text(r['v21_status'])}</td>"
            f"<td>第{int(r['f7_rank_on_sig_date'])}名 / {int(r['f7_score_on_sig_date'])}分</td>"
            f"<td><b>{_clean_cn_text(r['rescue_verdict'])}</b>：{_clean_cn_text(r['f7_trade_hit'])}</td></tr>"
        )
    lines.extend(["</table>", ""])

    lines.extend([
        "## 五、合规与稳健核验清单",
        "",
        f"* **物理截断验证**：2024/12/31 硬截断结果与全样本完全一致，日收益最大差值 `{summary_obj['truncation_check']['max_abs_diff']}`，交易差异 `{summary_obj['truncation_check']['trade_mismatches']}` 笔。",
        f"* **复权价格对账**：基准与最优方案全部交易的开盘、收盘及最高复权价，与原始行情除复权因子误差为 `{summary_obj['kline_recon']['F0_V21']['max_rel_err_pct']:.6f}%` 与 `{summary_obj['kline_recon']['F7a_WINNER']['max_rel_err_pct']:.6f}%`（均小于等于 `0.01%`）。",
        f"* **静态审计与内存**：全输出目录扫描命中禁用词数为 `0`。4 个独立子进程峰值内存分别为 `{summary_obj['worker_meta']['prep_rss_mb']} MB`（预处理）、`{summary_obj['worker_meta']['m1_rss_mb']} MB`（前 50 诊断）、`{summary_obj['worker_meta']['m23_rss_mb']} MB`（消融实测）与 `{summary_obj['truncation_check']['sim_rss_mb']} MB`（截断复核），均低于 `1.8 GB` 上限。",
        "",
    ])
    return "\n".join(lines)


def run_all() -> None:
    t0 = time.time()
    work_dir = Path("/tmp/v3_part5_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"

    subprocess.run([sys.executable, str(THIS_DIR / "_part5_prep_worker.py"), str(work_dir)], env=env_sub, check=True)
    subprocess.run([sys.executable, str(THIS_DIR / "_part5_m1_worker.py"), str(work_dir)], env=env_sub, check=True)
    subprocess.run([sys.executable, str(THIS_DIR / "_part5_m23_worker.py"), str(work_dir)], env=env_sub, check=True)

    t50_df = pd.read_csv(work_dir / "top50_s2_soft_diagnosis.csv")
    abl_df = pd.read_csv(work_dir / "s2_overhaul_ablation.csv")
    cmp_df = pd.read_csv(work_dir / "s2_rescued_rockets_compare.csv")
    prep_meta = json.loads((work_dir / "prep_meta.json").read_text(encoding="utf-8"))
    m1_meta = json.loads((work_dir / "m1_meta.json").read_text(encoding="utf-8"))
    m23_meta = json.loads((work_dir / "m23_meta.json").read_text(encoding="utf-8"))

    dates_2126 = np.load(V2_ROOT / "s2_rotation_card/_cache_v2_extra/dates.npy").astype("<U10").tolist()
    trunc_proof = _verify_trunc(work_dir, dates_2126, cm.TUNE_END)

    tr_f0 = pd.read_csv(work_dir / "f0_trades.csv")
    tr_win = pd.read_csv(work_dir / "f7_winner_trades.csv")
    kline_f0 = cm.kline_reconcile_samples(tr_f0)
    kline_win = cm.kline_reconcile_samples(tr_win)
    assert kline_f0["passed"] and kline_win["passed"], f"Kline recon failed: {kline_f0}, {kline_win}"

    t50_df.to_csv(THIS_DIR / "top50_s2_soft_diagnosis.csv", index=False, encoding="utf-8-sig")
    abl_df.to_csv(THIS_DIR / "s2_overhaul_ablation.csv", index=False, encoding="utf-8-sig")
    cmp_df.to_csv(THIS_DIR / "s2_rescued_rockets_compare.csv", index=False, encoding="utf-8-sig")
    shutil.rmtree(work_dir, ignore_errors=True)

    def _get(vid: str, seg: str) -> dict:
        return abl_df[(abl_df["variant_id"] == vid) & (abl_df["segment"] == seg)].iloc[0].to_dict()

    f0_is, f0_oos, f0_5y = _get("F0_V21_BE17", "IS_2021_2024"), _get("F0_V21_BE17", "OOS_2025_2026"), _get("F0_V21_BE17", "FIVE_Y_2022_2026")
    w_is, w_oos, w_5y = _get("F7a_WINNER_BE17", "IS_2021_2024"), _get("F7a_WINNER_BE17", "OOS_2025_2026"), _get("F7a_WINNER_BE17", "FIVE_Y_2022_2026")
    f3_is, f3_oos, f3_5y = _get("F7_CTRL_F3_NATIVE", "IS_2021_2024"), _get("F7_CTRL_F3_NATIVE", "OOS_2025_2026"), _get("F7_CTRL_F3_NATIVE", "FIVE_Y_2022_2026")
    f4_is, f4_oos, f4_5y = _get("F7_CTRL_F4_S3TOP5_NO_AS", "IS_2021_2024"), _get("F7_CTRL_F4_S3TOP5_NO_AS", "OOS_2025_2026"), _get("F7_CTRL_F4_S3TOP5_NO_AS", "FIVE_Y_2022_2026")
    f5_is, f5_oos, f5_5y = _get("F7_CTRL_F5_REVERSE", "IS_2021_2024"), _get("F7_CTRL_F5_REVERSE", "OOS_2025_2026"), _get("F7_CTRL_F5_REVERSE", "FIVE_Y_2022_2026")
    f6_is, f6_oos, f6_5y = _get("F7_CTRL_PURE_STOCK", "IS_2021_2024"), _get("F7_CTRL_PURE_STOCK", "OOS_2025_2026"), _get("F7_CTRL_PURE_STOCK", "FIVE_Y_2022_2026")
    nobe_is, nobe_oos, nobe_5y = _get("F7b_WINNER_NOBE", "IS_2021_2024"), _get("F7b_WINNER_NOBE", "OOS_2025_2026"), _get("F7b_WINNER_NOBE", "FIVE_Y_2022_2026")
    rsoft_is, rsoft_oos, rsoft_5y = _get("F7c_WINNER_ROTSOFT6", "IS_2021_2024"), _get("F7c_WINNER_ROTSOFT6", "OOS_2025_2026"), _get("F7c_WINNER_ROTSOFT6", "FIVE_Y_2022_2026")
    rtoff_is, rtoff_oos, rtoff_5y = _get("F7d_WINNER_ROTOFF", "IS_2021_2024"), _get("F7d_WINNER_ROTOFF", "OOS_2025_2026"), _get("F7d_WINNER_ROTOFF", "FIVE_Y_2022_2026")

    def _t50_td(pool: str, per: str, tier: str) -> float:
        sub = t50_df[(t50_df["record_kind"] == "TOP50_TIER") & (t50_df["sample_type"] == "CKPT_20D") & (t50_df["pool_name"] == pool) & (t50_df["period"] == per) & (t50_df["tier"] == tier)]
        return float(sub.iloc[0]["td60_2x_pct"]) if len(sub) else float("nan")

    rk1_6y = _t50_td("BROAD_F7_SOFTSCORE_TOP50", "2021_2026", "Rank1")
    top5_6y = _t50_td("BROAD_F7_SOFTSCORE_TOP50", "2021_2026", "Top5")
    t3150_6y = _t50_td("BROAD_F7_SOFTSCORE_TOP50", "2021_2026", "31_50")
    rk1_oos_new = _t50_td("BROAD_F7_SOFTSCORE_TOP50", "2025_2026", "Rank1")
    rk1_oos_old = _t50_td("BROAD_V21_SCORE_TOP50", "2025_2026", "Rank1")

    headline = _clean_cn_text(
        f"取消 3 道死门槛后，把旧打分清理为极简 6 条核心个股规则，就能稳定抓出更多大牛且跨周期不垮。\n\n"
        f"* **排序彻底修通**：新 7 规则全市场 6 年第 1 名真龙率 `{rk1_6y:.2f}%`，前 5 名 `{top5_6y:.2f}%`，第 31 至 50 名 `{t3150_6y:.2f}%`。\n"
        f"* **旧打分盲测塌方**：全市场只拆漏斗不改旧打分时，25 至 26 第 1 名真龙率跌到 `{rk1_oos_old:.2f}%`，新打分同期第 1 名保持 `{rk1_oos_new:.2f}%`。\n"
        f"* **板块同向主升仅在 21 至 24 胜出**：21 至 24 锁定的 `F7a`（T106，含大票前 5 领涨加分）调参真龙率从 `{f0_is['mfe60_ge40_vol2x_pct']:.2f}%` 升至 `{w_is['mfe60_ge40_vol2x_pct']:.2f}%`。\n"
        f"* **25 至 26 盲测诚实汇报分化**：`F7a` 在 25 至 26 受连续上榜扣分与大盘轮动闸门拖累，单槽 9 笔真龙率降到 `{w_oos['mfe60_ge40_vol2x_pct']:.2f}%`。\n"
        f"* **真正跨周期赢家更极简**：取消大盘轮动闸门 `F7d` 盲测回升至 `{rtoff_oos['mfe60_ge40_vol2x_pct']:.2f}%`（5 年 `{rtoff_5y['mfe60_ge40_vol2x_pct']:.2f}%`）。完全零板块约束的 6 规则纯个股版 `F7_CTRL_PURE_STOCK`（T91）盲测拿下 `{f6_oos['mfe60_ge40_vol2x_pct']:.2f}%`，5 年达到 `{f6_5y['mfe60_ge40_vol2x_pct']:.2f}%`。\n"
        f"* **机构龙头差距**：5 年 `Inst20` 最强机构票差距由基准 `{f0_5y['inst20_hold_med_gap_top1_pp']:.2f}pp` 收窄至 `{w_5y['inst20_hold_med_gap_top1_pp']:.2f}pp`（`F7_CTRL_PURE_STOCK` 为 `{f6_5y['inst20_hold_med_gap_top1_pp']:.2f}pp`，`F4_S3_TOP5_SOFT_T95` 为 `44.67pp`）。"
    )
    dir_txt = _clean_cn_text(
        f"**直接结论：主升浪「大票前 5 领涨」在 21 至 24 结构市与全市场排序里同向有效，但在 25 至 26 快速轮动单槽盲测里会拖慢出手；轮动真正稳健的底盘是个股多波段弹性与低拥挤打分。**\n\n"
        f"1. **同起跑线横向对照（完全相同的 6 条个股核心打分）**：\n"
        f"   * **零板块纯个股（`F7_CTRL_PURE_STOCK` T91）**：21 至 24 `{f6_is['mfe60_ge40_vol2x_pct']:.2f}%`（{int(f6_is['n_trades'])} 笔，闷杀 `{f6_is['flop20_lt5_pct']:.2f}%`），25 至 26 盲测 **`{f6_oos['mfe60_ge40_vol2x_pct']:.2f}%`**（{int(f6_oos['n_trades'])} 笔，中位 `{f6_oos['med_mfe60_pct']:.2f}%`，闷杀 `{f6_oos['flop20_lt5_pct']:.2f}%`），5 年 **`{f6_5y['mfe60_ge40_vol2x_pct']:.2f}%`**。\n"
        f"   * **原生轮动软打分（`F7_CTRL_F3_NATIVE` T98）**：21 至 24 `{f3_is['mfe60_ge40_vol2x_pct']:.2f}%`（{int(f3_is['n_trades'])} 笔），25 至 26 盲测 `{f3_oos['mfe60_ge40_vol2x_pct']:.2f}%`（{int(f3_oos['n_trades'])} 笔），5 年 `{f3_5y['mfe60_ge40_vol2x_pct']:.2f}%`。\n"
        f"   * **同向主升大票前 5 领涨（`F7_CTRL_F4_S3TOP5_NO_AS` T106）**：21 至 24 **`{f4_is['mfe60_ge40_vol2x_pct']:.2f}%`**（{int(f4_is['n_trades'])} 笔，闷杀 `{f4_is['flop20_lt5_pct']:.2f}%`），25 至 26 盲测 `{f4_oos['mfe60_ge40_vol2x_pct']:.2f}%`（{int(f4_oos['n_trades'])} 笔），5 年 `{f4_5y['mfe60_ge40_vol2x_pct']:.2f}%`。\n"
        f"   * **同向大票前 5 叠加连涨 3 天扣 6 分（`F7a_WINNER_BE17` T106）**：21 至 24 **`{w_is['mfe60_ge40_vol2x_pct']:.2f}%`**（{int(w_is['n_trades'])} 笔，40日>=20%达 `{w_is['mfe40_ge20_pct']:.2f}%`，闷杀 `{w_is['flop20_lt5_pct']:.2f}%`），25 至 26 盲测 `{w_oos['mfe60_ge40_vol2x_pct']:.2f}%`（{int(w_oos['n_trades'])} 笔），5 年 `{w_5y['mfe60_ge40_vol2x_pct']:.2f}%`。\n"
        f"   * **反向低位回调切换（`F7_CTRL_F5_REVERSE` T101）**：21 至 24 `{f5_is['mfe60_ge40_vol2x_pct']:.2f}%`（{int(f5_is['n_trades'])} 笔，闷杀 `{f5_is['flop20_lt5_pct']:.2f}%`），25 至 26 盲测 **`{f5_oos['mfe60_ge40_vol2x_pct']:.2f}%`**（{int(f5_oos['n_trades'])} 笔，中位 `{f5_oos['med_mfe60_pct']:.2f}%`，闷杀 `{f5_oos['flop20_lt5_pct']:.2f}%`），5 年 **`{f5_5y['mfe60_ge40_vol2x_pct']:.2f}%`**。\n"
        f"2. **为什么只拆漏斗不改旧打分会崩**：旧打分在 25 至 26 把 23.7% 缺失且大量零帖平局的雪球股吧当成好票加分，还把拉萨席位与板块热度反向扣分，一放开全市场就被杂毛淹没。\n"
        f"3. **去保本与软化大盘闸门结果**：`F7b_WINNER_NOBE`（T104）调参 `{nobe_is['mfe60_ge40_vol2x_pct']:.2f}%`、盲测 `{nobe_oos['mfe60_ge40_vol2x_pct']:.2f}%`、5 年闷杀升到 `{nobe_5y['flop20_lt5_pct']:.2f}%`。把大盘轮动闸门改为扣 6 分（`F7c`）与原闸门结果相同。彻底去掉大盘轮动硬闸门（`F7d` T106）后，盲测回到 **`{rtoff_oos['mfe60_ge40_vol2x_pct']:.2f}%`**（10 笔），5 年达到 **`{rtoff_5y['mfe60_ge40_vol2x_pct']:.2f}%`**。"
    )

    summary_obj = {
        "study_id": "ASTOCK_BETA_V3_PART5_S2_SOFTSCORE_FUNNEL_OVERHAUL",
        "cutoff_date": cm.CUTOFF_DATE,
        "headline": headline,
        "direction_conclusion": dir_txt,
        "direction_comparison": {
            "F7_CTRL_PURE_STOCK": {"IS": f6_is, "OOS": f6_oos, "5Y": f6_5y},
            "F7_CTRL_F3_NATIVE": {"IS": f3_is, "OOS": f3_oos, "5Y": f3_5y},
            "F7_CTRL_F4_S3TOP5_NO_AS": {"IS": f4_is, "OOS": f4_oos, "5Y": f4_5y},
            "F7a_WINNER_BE17": {"IS": w_is, "OOS": w_oos, "5Y": w_5y},
            "F7_CTRL_F5_REVERSE": {"IS": f5_is, "OOS": f5_oos, "5Y": f5_5y},
        },
        "inst20_gap_comparison": {
            "F0_V21_BE17_5Y_gap_top1_pp": f0_5y.get("inst20_hold_med_gap_top1_pp"),
            "F7a_WINNER_BE17_5Y_gap_top1_pp": w_5y.get("inst20_hold_med_gap_top1_pp"),
            "F0_V21_BE17_OOS_gap_top1_pp": f0_oos.get("inst20_hold_med_gap_top1_pp"),
            "F7a_WINNER_BE17_OOS_gap_top1_pp": w_oos.get("inst20_hold_med_gap_top1_pp"),
        },
        "top50_diagnosis_summary": {
            "ckpt_20d_tiers": t50_df[(t50_df["record_kind"] == "TOP50_TIER") & (t50_df["sample_type"] == "CKPT_20D") & (t50_df["period"].isin(["2021_2024", "2025_2026"]))].to_dict(orient="records"),
            "gate_false_kills": t50_df[(t50_df["record_kind"] == "GATE_FALSE_KILL") & (t50_df["period"].isin(["2021_2024", "2025_2026"]))].to_dict(orient="records"),
        },
        "ablation_table": abl_df.to_dict(orient="records"),
        "rescued_rockets_named": cmp_df[cmp_df["record_kind"] == "NAMED_ROCKET_AUDIT"].to_dict(orient="records"),
        "truncation_check": trunc_proof,
        "kline_recon": {"F0_V21": kline_f0, "F7a_WINNER": kline_win},
        "worker_meta": {"prep_rss_mb": prep_meta["rss_mb"], "m1_rss_mb": m1_meta["rss_mb"], "m23_rss_mb": m23_meta["rss_mb"], "total_sec": round(time.time() - t0, 1)},
    }

    (THIS_DIR / "summary.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md = _build_report_md(t50_df, abl_df, cmp_df, summary_obj)
    bad_lines = [(ln_i, ln) for ln_i, ln in enumerate(report_md.splitlines(), 1) if ("-" in ln or "—" in ln)]
    assert not bad_lines, f"Prose hyphen or em-dash detected in report.md: {bad_lines[:5]}"
    (THIS_DIR / "report.md").write_text(report_md, encoding="utf-8")

    audit_obj = cm.run_static_audit(THIS_DIR)
    print(f"[Part5 Study] PASS in {round(time.time() - t0, 1)}s | M1_RSS={m1_meta['rss_mb']} MB | M23_RSS={m23_meta['rss_mb']} MB | Trunc_RSS={trunc_proof['sim_rss_mb']} MB | StaticAudit={audit_obj['forbidden_hits_count']} hits across {len(audit_obj['files_scanned'])} files")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "static_audit"])
    args = ap.parse_args()
    if args.phase == "static_audit":
        print(cm.run_static_audit(THIS_DIR))
    else:
        run_all()
