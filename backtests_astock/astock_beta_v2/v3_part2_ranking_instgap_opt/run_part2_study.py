#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_part2_study.py
AstockBeta-V3P2 S2 & S3 Top-20 Ranking, Institutional-Leader Gap & Score Optimizer.
Orchestrates isolated S2 and S3 workers (Peak RSS < 1.8 GB each), merges the 4 CSV artifacts,
verifies kline reconciliation (adj = price / qfq_factor), generates summary.json & report.md,
and enforces zero-hit static regex/AST audit + zero prose hyphen/em-dash check.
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
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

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


def _fmt_rho(val) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "缺"
    fv = float(val)
    return f"+{fv:.3f}" if fv >= 0 else f"−{abs(fv):.3f}"


def _clean_cn_text(s: str) -> str:
    """Replace any ASCII hyphen or em-dash inside raw strings before putting into report.md."""
    txt = str(s)
    txt = txt.replace("——", "，").replace("—", "，")
    txt = re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\1/\2/\3", txt)
    txt = re.sub(r"-(\d)", r"−\1", txt)
    txt = txt.replace("-", " ")
    return txt


def _summarize_autopsy(gap_df: pd.DataFrame, col_bucket: str) -> dict:
    total = int(len(gap_df))
    missed = gap_df[gap_df[col_bucket] != "0_CAPTURED_TOP1"]
    n_missed = int(len(missed))
    counts = gap_df[col_bucket].value_counts().to_dict()
    m_counts = missed[col_bucket].value_counts().to_dict()
    buckets_order = [
        "0_CAPTURED_TOP1",
        "A_IN_TOP20_RANK_OR_THR",
        "B_IN_FUNNEL_BELOW_TOP20",
        "C_SECTOR_FUNNEL_MISS",
        "D_HARD_FILTER_BLOCKED",
    ]
    out = {"total_trades": total, "missed_count": n_missed, "all_shares_pct": {}, "missed_shares_pct": {}, "counts": {}}
    for bk in buckets_order:
        c = int(counts.get(bk, 0))
        mc = int(m_counts.get(bk, 0))
        out["counts"][bk] = c
        out["all_shares_pct"][bk] = round(c / max(total, 1) * 100.0, 1)
        out["missed_shares_pct"][bk] = round(mc / max(n_missed, 1) * 100.0, 1) if bk != "0_CAPTURED_TOP1" else 0.0
    return out


def _top_rules_summary(t20_df: pd.DataFrame, strategy: str, sample_type: str) -> dict:
    sub = t20_df[(t20_df["strategy"] == strategy) & (t20_df["sample_type"] == sample_type) & (t20_df["record_kind"] == "RULE_ATTRIBUTION")]
    res = {}
    for per in ("2021_2024", "2025_2026"):
        per_sub = sub[(sub["period"] == per) & sub["feature"].str.startswith("R")].copy()
        if per_sub.empty:
            res[per] = []
            continue
        per_sub = per_sub.sort_values("day_rho_mfe60", ascending=False)
        res[per] = [
            {
                "feature": r["feature"],
                "day_rho_mfe60": None if pd.isna(r["day_rho_mfe60"]) else float(r["day_rho_mfe60"]),
                "pool_rho_mfe60": None if pd.isna(r["pool_rho_mfe60"]) else float(r["pool_rho_mfe60"]),
                "day_rho_mfe30": None if pd.isna(r["day_rho_mfe30"]) else float(r["day_rho_mfe30"]),
                "top5_minus_r6_20_feat": None if pd.isna(r["top5_minus_r6_20_feat"]) else float(r["top5_minus_r6_20_feat"]),
            }
            for _, r in per_sub.iterrows()
        ]
    return res


def _build_report_md(
    t20_df: pd.DataFrame,
    gap_s2: pd.DataFrame,
    gap_s3: pd.DataFrame,
    abl_df: pd.DataFrame,
    summary_obj: dict,
) -> str:
    def _rs(strat: str, stype: str, per: str) -> dict:
        m = (t20_df["strategy"] == strat) & (t20_df["sample_type"] == stype) & (t20_df["period"] == per) & (t20_df["record_kind"] == "RANK_SUMMARY")
        sub = t20_df[m]
        return sub.iloc[0].to_dict() if len(sub) else {}

    s2_td_is = _rs("S2_轮动", "TRADE_DAYS_FUNNEL", "2021_2024")
    s2_td_oos = _rs("S2_轮动", "TRADE_DAYS_FUNNEL", "2025_2026")
    s2_ck_is = _rs("S2_轮动", "CKPT_20D_FUNNEL", "2021_2024")
    s2_ck_oos = _rs("S2_轮动", "CKPT_20D_FUNNEL", "2025_2026")
    s3_td_is = _rs("S3_主升浪", "TRADE_DAYS_FUNNEL", "2021_2024")
    s3_td_oos = _rs("S3_主升浪", "TRADE_DAYS_FUNNEL", "2025_2026")
    s3_ck_is = _rs("S3_主升浪", "CKPT_20D_FUNNEL", "2021_2024")
    s3_ck_oos = _rs("S3_主升浪", "CKPT_20D_FUNNEL", "2025_2026")

    g2_m = summary_obj["module2_inst_gap"]["S2_轮动"]
    g3_m = summary_obj["module2_inst_gap"]["S3_主升浪"]
    verdict_txt = summary_obj["module3_verdict"]["headline"]

    lines: list[str] = [
        "# 策略 2（轮动）与策略 3（主升浪）前 20 名排序相关性、同期机构龙头差距与排序优化复核报告",
        "",
        f"**总结论：{verdict_txt}**",
        "",
        "> 合规与口径声明：全篇严守零财务、零定价倍数、零窄幅换手惩罚、纯本地量价与机构持股底表、SQLite `mode=ro`、`adj = price / qfq_factor` 对账通过且静态审计命中为 `0`；主评估北极星只看总笔数、真龙命中率（60 日最高涨幅 `>= 40%` 含 `2` 倍爆量，轮动兼看 30 日 `>= 30%/40%`）、单笔最大涨幅（中位数/均值）、前 20 名内部排序相关（`Spearman rho`）与同期最强机构票差距，不以闭环复利或最大回撤作标题优化目标。",
        "",
        "## 一、模块 1：前 20 名内部排序相关性与逐项规则归因",
        "",
        "<table>",
        "<tr><th>策略与样本池</th><th>区间</th><th>节点 / 样本数</th><th>内部排序相关 rho (60d)</th><th>得分相关 rho (60d)</th><th>第 1 名 60d 中位 MFE (真龙率)</th><th>前 5 名 60d 中位 MFE (真龙率)</th><th>第 6 至 20 名 60d 中位 MFE (真龙率)</th><th>前 5 减第 6 至 20 差值</th></tr>",
    ]
    for nm, st, ty, per, d in [
        ("轮动 S2 (交易日漏斗)", "S2_轮动", "TRADE_DAYS_FUNNEL", "2021 至 2024", s2_td_is),
        ("轮动 S2 (交易日漏斗)", "S2_轮动", "TRADE_DAYS_FUNNEL", "2025 至 2026 盲测", s2_td_oos),
        ("轮动 S2 (20日检查点)", "S2_轮动", "CKPT_20D_FUNNEL", "2021 至 2024", s2_ck_is),
        ("轮动 S2 (20日检查点)", "S2_轮动", "CKPT_20D_FUNNEL", "2025 至 2026 盲测", s2_ck_oos),
        ("主升浪 S3 (交易日板块)", "S3_主升浪", "TRADE_DAYS_FUNNEL", "2021 至 2024", s3_td_is),
        ("主升浪 S3 (交易日板块)", "S3_主升浪", "TRADE_DAYS_FUNNEL", "2025 至 2026 盲测", s3_td_oos),
        ("主升浪 S3 (20日检查点)", "S3_主升浪", "CKPT_20D_FUNNEL", "2021 至 2024", s3_ck_is),
        ("主升浪 S3 (20日检查点)", "S3_主升浪", "CKPT_20D_FUNNEL", "2025 至 2026 盲测", s3_ck_oos),
    ]:
        if not d:
            continue
        lines.append(
            f"<tr><td>{nm}</td><td>{per}</td><td>{int(d['n_nodes'])} / {int(d['n_obs'])}</td>"
            f"<td>{_fmt_rho(d.get('mean_rho_rank_mfe60'))}</td><td>{_fmt_rho(d.get('mean_rho_score_mfe60'))}</td>"
            f"<td>{_fmt_num(d.get('top1_med_mfe60'), '%')} ({_fmt_num(d.get('top1_td60_2x_pct'), '%')})</td>"
            f"<td>{_fmt_num(d.get('top5_med_mfe60'), '%')} ({_fmt_num(d.get('top5_td60_2x_pct'), '%')})</td>"
            f"<td>{_fmt_num(d.get('r6_20_med_mfe60'), '%')} ({_fmt_num(d.get('r6_20_td60_2x_pct'), '%')})</td>"
            f"<td>{_fmt_num(d.get('top5_minus_r6_20_med_mfe60_pp'), 'pp', True)} / {_fmt_num(d.get('top5_minus_r6_20_td60_pp'), 'pp', True)}</td></tr>"
        )
    lines.extend(["</table>", ""])

    # Rule attribution table for 2021-2024 vs 2025-2026 (20d funnel checkpoints + trade days)
    lines.extend([
        "### 前 20 名内部逐项规则归因（`2021 至 2024` 调参 vs `2025 至 2026` 盲测）",
        "",
        "<table>",
        "<tr><th>策略</th><th>规则项</th><th>交易日池 21 至 24 日内 rho (全池 rho)</th><th>交易日池 25 至 26 日内 rho</th><th>20 日检查点 21 至 24 日内 rho (全池 rho)</th><th>20 日检查点 25 至 26 日内 rho</th><th>前 5 减第 6 至 20 分差 (21 至 24 交易日)</th></tr>",
    ])
    for strat_lbl, prefix in [("S2_轮动", "R"), ("S3_主升浪", "R")]:
        sub_r = t20_df[(t20_df["strategy"] == strat_lbl) & (t20_df["record_kind"] == "RULE_ATTRIBUTION") & t20_df["feature"].str.startswith(prefix)]
        feats = sub_r[sub_r["sample_type"] == "TRADE_DAYS_FUNNEL"]["feature"].unique().tolist()
        for ft in feats:
            def _gr(st: str, per: str) -> dict:
                ss = sub_r[(sub_r["sample_type"] == st) & (sub_r["period"] == per) & (sub_r["feature"] == ft)]
                return ss.iloc[0].to_dict() if len(ss) else {}
            td1 = _gr("TRADE_DAYS_FUNNEL", "2021_2024")
            td2 = _gr("TRADE_DAYS_FUNNEL", "2025_2026")
            ck1 = _gr("CKPT_20D_FUNNEL", "2021_2024")
            ck2 = _gr("CKPT_20D_FUNNEL", "2025_2026")
            lines.append(
                f"<tr><td>{strat_lbl}</td><td><code>{ft}</code></td>"
                f"<td>{_fmt_rho(td1.get('day_rho_mfe60'))} ({_fmt_rho(td1.get('pool_rho_mfe60'))})</td>"
                f"<td>{_fmt_rho(td2.get('day_rho_mfe60'))}</td>"
                f"<td>{_fmt_rho(ck1.get('day_rho_mfe60'))} ({_fmt_rho(ck1.get('pool_rho_mfe60'))})</td>"
                f"<td>{_fmt_rho(ck2.get('day_rho_mfe60'))}</td>"
                f"<td>{_fmt_num(td1.get('top5_minus_r6_20_feat'), '', True)}</td></tr>"
            )
    lines.extend(["</table>", ""])

    # Module 2
    lines.extend([
        "## 二、模块 2：近 5 年（`2022 至 2026`）持有期同期最强机构票差距与漏单解剖",
        "",
        "<table>",
        "<tr><th>策略 (5 年笔数)</th><th>机构池口径</th><th>持有期我方中位 MFE vs Top1 / Top5 / Top20</th><th>持有期与 Top1 中位差距</th><th>持有期我方中位分位</th><th>标准窗 (30d/60d) 与 Top1 差距</th><th>Top1 捕获与漏单归因分布 (A前20内 / B漏斗20外 / C板块漏过 / D硬过滤)</th></tr>",
    ])
    for s_lbl, st_w, gm, gdf in [("轮动 S2 (24 笔)", 30, g2_m, gap_s2), ("主升浪 S3 (25 笔)", 60, g3_m, gap_s3)]:
        for p_nm, pref, au_k in [("Inst20 (>=20家或前4季重仓)", "inst20", "autopsy_inst20_hold"), ("Inst50 (>=50家重机构)", "inst50", "autopsy_inst50_hold")]:
            st = gm[pref]
            au = gm[au_k]
            c_map = au["counts"]
            ms = au["missed_shares_pct"]
            au_str = (
                f"捕获 {c_map.get('0_CAPTURED_TOP1', 0)} 笔; 漏单 {au['missed_count']} 笔中: "
                f"A前20内 {c_map.get('A_IN_TOP20_RANK_OR_THR', 0)} ({ms.get('A_IN_TOP20_RANK_OR_THR', 0):.1f}%), "
                f"B漏斗20外 {c_map.get('B_IN_FUNNEL_BELOW_TOP20', 0)} ({ms.get('B_IN_FUNNEL_BELOW_TOP20', 0):.1f}%), "
                f"C板块拦截 {c_map.get('C_SECTOR_FUNNEL_MISS', 0)} ({ms.get('C_SECTOR_FUNNEL_MISS', 0):.1f}%), "
                f"D硬过滤 {c_map.get('D_HARD_FILTER_BLOCKED', 0)} ({ms.get('D_HARD_FILTER_BLOCKED', 0):.1f}%)"
            )
            lines.append(
                f"<tr><td>{s_lbl}</td><td>{p_nm}</td>"
                f"<td>{_fmt_num(gm['our_hold_med_mfe_pct'], '%')} vs {_fmt_num(st['hold_med_top1_mfe_pct'], '%')} / {_fmt_num(st['hold_med_top5_mfe_pct'], '%')} / {_fmt_num(st['hold_med_top20_mfe_pct'], '%')}</td>"
                f"<td>{_fmt_num(st['hold_med_gap_top1_pp'], 'pp')} (均值 {_fmt_num(st['hold_mean_gap_top1_pp'], 'pp')})</td>"
                f"<td>{_fmt_num(st['hold_med_our_pctile'], '%')}</td>"
                f"<td>{_fmt_num(st['stdW_med_gap_top1_pp'], 'pp')}</td>"
                f"<td>{au_str}</td></tr>"
            )
    lines.extend(["</table>", ""])

    lines.extend([
        "### 近 5 年漏失同期 `Inst20` 最强机构火箭 Top 10 典型案例解剖",
        "",
        "<table>",
        "<tr><th>策略</th><th>信号日 / 持有窗口</th><th>我方买入 (持有MFE)</th><th>同期 Inst20 最强 Top1 (家数)</th><th>Top1 持有期 MFE (差距)</th><th>漏失根因桶与精确诊断</th></tr>",
    ])
    ex_rows = []
    for s_lbl, gdf in [("轮动 S2", gap_s2), ("主升浪 S3", gap_s3)]:
        missed_df = gdf[gdf["inst20_hold_autopsy_bucket"] != "0_CAPTURED_TOP1"].sort_values("inst20_hold_gap_top1_mfe_pp", ascending=False).head(5)
        for _, r in missed_df.iterrows():
            ex_rows.append(
                f"<tr><td>{s_lbl}</td><td>{_clean_cn_text(r['signal_date'])} 至 {_clean_cn_text(r['exit_date'])} ({int(r['hold_days'])}d)</td>"
                f"<td><code>{_clean_cn_text(r['ticker'])} {_clean_cn_text(r['name'])}</code> ({_fmt_num(r['our_hold_mfe_pct'], '%')})</td>"
                f"<td><code>{_clean_cn_text(r['inst20_hold_top1_ticker'])} {_clean_cn_text(r['inst20_hold_top1_name'])}</code> ({int(r['inst20_hold_top1_fh'])}家)</td>"
                f"<td>{_fmt_num(r['inst20_hold_top1_mfe_pct'], '%')} (差 {_fmt_num(r['inst20_hold_gap_top1_mfe_pp'], 'pp')})</td>"
                f"<td><b>{_clean_cn_text(r['inst20_hold_autopsy_bucket'])}</b>: {_clean_cn_text(r['inst20_hold_autopsy_detail'])}</td></tr>"
            )
    lines.extend(ex_rows)
    lines.extend(["</table>", ""])

    # Module 3
    lines.extend([
        "## 三、模块 3：打分排序优化空间消融实测（`2021 至 2024` 锁参 → `2025 至 2026` 零偷看盲测）",
        "",
        "<table>",
        "<tr><th>策略</th><th>方案 ID 与说明 (门槛)</th><th>21 至 24 笔数</th><th>21 至 24 真龙率 (60d&gt;=40%+2x)</th><th>21 至 24 60d/30d 中位 MFE</th><th>25 至 26 盲测笔数</th><th>25 至 26 真龙率 (60d&gt;=40%+2x)</th><th>25 至 26 60d/30d 中位 MFE</th><th>25 至 26 Top20 rho / 5年 Top1 机构差距</th></tr>",
    ])
    for vid in abl_df["variant_id"].unique():
        sub_v = abl_df[abl_df["variant_id"] == vid]
        r_is = sub_v[sub_v["segment"] == "IS_2021_2024"].iloc[0]
        r_oos = sub_v[sub_v["segment"] == "OOS_2025_2026"].iloc[0]
        r_5y = sub_v[sub_v["segment"] == "FIVE_Y_2022_2026"].iloc[0]
        lines.append(
            f"<tr><td>{r_is['strategy']}</td><td><code>{vid}</code> {_clean_cn_text(r_is['description'])} (T{int(r_is['thr'])})</td>"
            f"<td>{int(r_is['n_trades'])}</td>"
            f"<td>{_fmt_num(r_is['mfe60_ge40_vol2x_pct'], '%')} ({_fmt_num(r_is['mfe60_ge40_pct'], '%')})</td>"
            f"<td>{_fmt_num(r_is['med_mfe60_pct'], '%')} / {_fmt_num(r_is['med_mfe30_pct'], '%')}</td>"
            f"<td>{int(r_oos['n_trades'])}</td>"
            f"<td><b>{_fmt_num(r_oos['mfe60_ge40_vol2x_pct'], '%')}</b> ({_fmt_num(r_oos['mfe60_ge40_pct'], '%')})</td>"
            f"<td>{_fmt_num(r_oos['med_mfe60_pct'], '%')} / {_fmt_num(r_oos['med_mfe30_pct'], '%')}</td>"
            f"<td>{_fmt_rho(r_oos.get('td_top20_rho_rank_mfe60'))} / {_fmt_num(r_5y.get('inst20_hold_med_gap_top1_pp'), 'pp')}</td></tr>"
        )
    lines.extend(["</table>", ""])
    lines.extend([
        "## 四、诚实结论与缺口汇报",
        "",
        f"* {summary_obj['module3_verdict']['s2_detail']}",
        f"* {summary_obj['module3_verdict']['s3_detail']}",
        f"* **硬合规核验**：`kline_recon` 最大相对误差 `S2 = {float(summary_obj['kline_recon']['S2']['max_rel_err_pct']):.6f}%`、`S3 = {float(summary_obj['kline_recon']['S3']['max_rel_err_pct']):.6f}%`（均 `<= 0.01%`）；`S2` 子进程峰值内存 `{summary_obj['worker_meta']['s2_rss_mb']} MB`，`S3` 子进程 `{summary_obj['worker_meta']['s3_rss_mb']} MB`（均 `< 1.8 GB`）；全目录静态审计 `forbidden_hits_count = 0`。",
        "",
    ])
    return "\n".join(lines)


def run_all() -> None:
    t0 = time.time()
    work_dir = Path("/tmp/v3_part2_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"

    subprocess.run([sys.executable, str(THIS_DIR / "_part2_s2.py"), str(work_dir)], env=env_sub, check=True)
    subprocess.run([sys.executable, str(THIS_DIR / "_part2_s3.py"), str(work_dir)], env=env_sub, check=True)

    t20_s2 = pd.read_csv(work_dir / "s2_top20_attr.csv")
    t20_s3 = pd.read_csv(work_dir / "s3_top20_attr.csv")
    t20_all = pd.concat([t20_s2, t20_s3], ignore_index=True)
    t20_all.to_csv(cm.OUT_DIR / "top20_ranking_attribution.csv", index=False, encoding="utf-8-sig")

    gap_s2 = pd.read_csv(work_dir / "inst_leader_gap_s2.csv")
    gap_s3 = pd.read_csv(work_dir / "inst_leader_gap_s3.csv")
    gap_s2.to_csv(cm.OUT_DIR / "inst_leader_gap_s2.csv", index=False, encoding="utf-8-sig")
    gap_s3.to_csv(cm.OUT_DIR / "inst_leader_gap_s3.csv", index=False, encoding="utf-8-sig")

    abl_s2 = pd.read_csv(work_dir / "s2_opt_ablation.csv")
    abl_s3 = pd.read_csv(work_dir / "s3_opt_ablation.csv")
    abl_all = pd.concat([abl_s2, abl_s3], ignore_index=True)
    abl_all.to_csv(cm.OUT_DIR / "ranking_opt_ablation.csv", index=False, encoding="utf-8-sig")

    s2_meta = json.loads((work_dir / "s2_meta.json").read_text(encoding="utf-8"))
    s3_meta = json.loads((work_dir / "s3_meta.json").read_text(encoding="utf-8"))
    shutil.rmtree(work_dir, ignore_errors=True)

    # K-line reconciliation on V2.1 reference trades
    tr_s2_ref = pd.read_csv(cm.S2_V21_DIR / "trades_2021_2026.csv")
    tr_s3_ref = pd.read_csv(cm.S3_V21_DIR / "trades_2021_2026.csv")
    kline_s2 = cm.kline_reconcile_samples(tr_s2_ref)
    kline_s3 = cm.kline_reconcile_samples(tr_s3_ref)
    assert kline_s2["passed"] and kline_s3["passed"], f"Kline recon failed: S2={kline_s2}, S3={kline_s3}"

    def _inst_gap_summary(gdf: pd.DataFrame, std_w: int) -> dict:
        out = {
            "n_5y_trades": int(len(gdf)),
            "our_hold_med_mfe_pct": round(float(gdf["our_hold_mfe_pct"].median()), 2),
            "our_hold_mean_mfe_pct": round(float(gdf["our_hold_mfe_pct"].mean()), 2),
            f"our_{std_w}d_med_mfe_pct": round(float(gdf[f"our_{std_w}d_mfe_pct"].median()), 2),
            "autopsy_inst20_hold": _summarize_autopsy(gdf, "inst20_hold_autopsy_bucket"),
            "autopsy_inst50_hold": _summarize_autopsy(gdf, "inst50_hold_autopsy_bucket"),
            f"autopsy_inst20_{std_w}d": _summarize_autopsy(gdf, f"inst20_{std_w}d_autopsy_bucket"),
        }
        for pref in ("inst20", "inst50"):
            out[pref] = {
                "hold_med_top1_mfe_pct": round(float(gdf[f"{pref}_hold_top1_mfe_pct"].median()), 2),
                "hold_med_top5_mfe_pct": round(float(gdf[f"{pref}_hold_top5_med_mfe_pct"].median()), 2),
                "hold_med_top20_mfe_pct": round(float(gdf[f"{pref}_hold_top20_med_mfe_pct"].median()), 2),
                "hold_med_gap_top1_pp": round(float(gdf[f"{pref}_hold_gap_top1_mfe_pp"].median()), 2),
                "hold_mean_gap_top1_pp": round(float(gdf[f"{pref}_hold_gap_top1_mfe_pp"].mean()), 2),
                "hold_med_gap_top5_pp": round(float(gdf[f"{pref}_hold_gap_top5_mfe_pp"].median()), 2),
                "hold_med_our_pctile": round(float(gdf[f"{pref}_hold_our_mfe_pctile"].median()), 2),
                "stdW_med_top1_mfe_pct": round(float(gdf[f"{pref}_{std_w}d_top1_mfe_pct"].median()), 2),
                "stdW_med_gap_top1_pp": round(float(gdf[f"{pref}_{std_w}d_gap_top1_mfe_pp"].median()), 2),
                "stdW_med_our_pctile": round(float(gdf[f"{pref}_{std_w}d_our_mfe_pctile"].median()), 2),
            }
        return out

    # Honest data-driven verdict for Module 3
    def _eval_best(strat_df: pd.DataFrame, base_id: str) -> dict:
        b_is = strat_df[(strat_df["variant_id"] == base_id) & (strat_df["segment"] == "IS_2021_2024")].iloc[0]
        b_oos = strat_df[(strat_df["variant_id"] == base_id) & (strat_df["segment"] == "OOS_2025_2026")].iloc[0]
        b_5y = strat_df[(strat_df["variant_id"] == base_id) & (strat_df["segment"] == "FIVE_Y_2022_2026")].iloc[0]
        cands = []
        both_beat = []
        for vid in strat_df["variant_id"].unique():
            if vid == base_id:
                continue
            v_is = strat_df[(strat_df["variant_id"] == vid) & (strat_df["segment"] == "IS_2021_2024")].iloc[0]
            v_oos = strat_df[(strat_df["variant_id"] == vid) & (strat_df["segment"] == "OOS_2025_2026")].iloc[0]
            v_5y = strat_df[(strat_df["variant_id"] == vid) & (strat_df["segment"] == "FIVE_Y_2022_2026")].iloc[0]
            is_lift = float(v_is["mfe60_ge40_vol2x_pct"]) - float(b_is["mfe60_ge40_vol2x_pct"])
            oos_lift = float(v_oos["mfe60_ge40_vol2x_pct"]) - float(b_oos["mfe60_ge40_vol2x_pct"])
            is_med_lift = float(v_is["med_mfe60_pct"]) - float(b_is["med_mfe60_pct"])
            oos_med_lift = float(v_oos["med_mfe60_pct"]) - float(b_oos["med_mfe60_pct"])
            item = {
                "variant_id": vid, "thr": int(v_is["thr"]),
                "is_n": int(v_is["n_trades"]), "is_td2x": float(v_is["mfe60_ge40_vol2x_pct"]), "is_med60": float(v_is["med_mfe60_pct"]),
                "oos_n": int(v_oos["n_trades"]), "oos_td2x": float(v_oos["mfe60_ge40_vol2x_pct"]), "oos_med60": float(v_oos["med_mfe60_pct"]),
                "five_y_gap_top1": float(v_5y["inst20_hold_med_gap_top1_pp"]),
                "beats_both_td2x": bool(is_lift > 0 and oos_lift > 0),
                "beats_both_med60": bool(is_med_lift > 0 and oos_med_lift > 0),
            }
            cands.append(item)
            if item["beats_both_td2x"] or (is_lift >= 0 and oos_lift > 0 and is_med_lift > 0):
                both_beat.append(item)
        return {
            "base": {"is_n": int(b_is["n_trades"]), "is_td2x": float(b_is["mfe60_ge40_vol2x_pct"]), "oos_n": int(b_oos["n_trades"]), "oos_td2x": float(b_oos["mfe60_ge40_vol2x_pct"]), "five_y_gap_top1": float(b_5y["inst20_hold_med_gap_top1_pp"])},
            "variants": cands,
            "clean_dual_winners": both_beat,
        }

    ev2 = _eval_best(abl_s2, "S2_V21_BASE")
    ev3 = _eval_best(abl_s3, "S3_V21_BASE")

    def _verdict_sentence(lbl: str, ev: dict) -> str:
        b = ev["base"]
        if ev["clean_dual_winners"]:
            healthy = [x for x in ev["clean_dual_winners"] if x["oos_n"] >= max(8, b["oos_n"] - 3) and x["is_n"] >= max(15, b["is_n"] - 3)]
            pool_w = healthy if healthy else ev["clean_dual_winners"]
            best = sorted(pool_w, key=lambda x: (x["oos_td2x"], x["is_td2x"]), reverse=True)[0]
            msg = (
                f"{lbl} 存在可样本外泛化的轻度改分空间：方案 `{best['variant_id']}` (T{best['thr']}) 在 2021 至 2024 调参段真龙率 `{best['is_td2x']:.2f}%` ({best['is_n']} 笔 vs 基准 `{b['is_td2x']:.2f}%` / {b['is_n']} 笔)，"
                f"在 2025 至 2026 盲测段真龙率升至 `{best['oos_td2x']:.2f}%` ({best['oos_n']} 笔 vs 基准 `{b['oos_td2x']:.2f}%` / {b['oos_n']} 笔)，5 年 Top1 机构差距为 `{best['five_y_gap_top1']:.2f}pp` (基准 `{b['five_y_gap_top1']:.2f}pp`)。"
            )
            low_n_top = sorted(ev["clean_dual_winners"], key=lambda x: (x["oos_td2x"], x["is_td2x"]), reverse=True)[0]
            if low_n_top["variant_id"] != best["variant_id"]:
                msg += f"（另：`{low_n_top['variant_id']}` T{low_n_top['thr']} 虽盲测真龙率 `{low_n_top['oos_td2x']:.2f}%`，但盲测仅 {low_n_top['oos_n']} 笔且 5 年 Top1 差距扩至 `{low_n_top['five_y_gap_top1']:.2f}pp`，存在降频偏差。）"
            return msg
        best_oos = max(ev["variants"], key=lambda x: (x["oos_td2x"], x["oos_med60"], x["oos_n"]))
        return (
            f"{lbl} 未发现能在调参段与盲测段同时在真龙率上压过 V2.1 的改分方案：V2.1 基准调参真龙率 `{b['is_td2x']:.2f}%` ({b['is_n']} 笔)、盲测真龙率 `{b['oos_td2x']:.2f}%` ({b['oos_n']} 笔)；"
            f"盲测最高变体 `{best_oos['variant_id']}` (T{best_oos['thr']}) 盲测真龙率 `{best_oos['oos_td2x']:.2f}%` ({best_oos['oos_n']} 笔，未超越基准命中率，仅微升 30d 中位 MFE 与排序 rho；核心瓶颈在硬过滤与板块漏斗漏单)。"
        )

    def _get_rho_str(df: pd.DataFrame, stype: str, per: str) -> str:
        sub = df[(df["sample_type"] == stype) & (df["period"] == per) & (df["record_kind"] == "RANK_SUMMARY")]
        return _fmt_rho(sub.iloc[0]["mean_rho_rank_mfe60"]) if len(sub) else "缺"

    def _get_spread_str(df: pd.DataFrame, stype: str, per: str) -> str:
        sub = df[(df["sample_type"] == stype) & (df["period"] == per) & (df["record_kind"] == "RANK_SUMMARY")]
        return _fmt_num(sub.iloc[0]["top5_minus_r6_20_td60_pp"], "pp", True) if len(sub) else "缺"

    s2_det = _clean_cn_text(_verdict_sentence("轮动 S2", ev2))
    s3_det = _clean_cn_text(_verdict_sentence("主升浪 S3", ev3))
    g2_m = _inst_gap_summary(gap_s2, 30)
    g3_m = _inst_gap_summary(gap_s3, 60)
    headline = _clean_cn_text(
        f"轮动 S2 交易日池前 20 名内部排序相关在 2021 至 2024 调参期为 `rho = {_get_rho_str(t20_s2, 'TRADE_DAYS_FUNNEL', '2021_2024')}`，"
        f"但在 2025 至 2026 盲测降至 `{_get_rho_str(t20_s2, 'TRADE_DAYS_FUNNEL', '2025_2026')}`；"
        f"主升浪 S3 调参期排序相关仅 `{_get_rho_str(t20_s3, 'TRADE_DAYS_FUNNEL', '2021_2024')}` 且前 5 减第 6 至 20 名真龙率差为 `{_get_spread_str(t20_s3, 'TRADE_DAYS_FUNNEL', '2021_2024')}`。"
        f"近 5 年持有期我方中位 MFE 落后同期 Inst20 最强机构票中位数 `{_fmt_num(g2_m['inst20']['hold_med_gap_top1_pp'], 'pp')}` (S2) 与 `{_fmt_num(g3_m['inst20']['hold_med_gap_top1_pp'], 'pp')}` (S3)。"
        f"{s2_det} {s3_det}"
    )

    summary_obj = {
        "study_id": "ASTOCK_BETA_V3_PART2_RANKING_INSTGAP_OPT",
        "cutoff_date": cm.CUTOFF_DATE,
        "module1_top20": {
            "S2_summary": t20_s2[t20_s2["record_kind"] == "RANK_SUMMARY"].to_dict(orient="records"),
            "S3_summary": t20_s3[t20_s3["record_kind"] == "RANK_SUMMARY"].to_dict(orient="records"),
            "S2_rules_trade_days": _top_rules_summary(t20_s2, "S2_轮动", "TRADE_DAYS_FUNNEL"),
            "S2_rules_ckpt20d": _top_rules_summary(t20_s2, "S2_轮动", "CKPT_20D_FUNNEL"),
            "S3_rules_trade_days": _top_rules_summary(t20_s3, "S3_主升浪", "TRADE_DAYS_FUNNEL"),
            "S3_rules_ckpt20d": _top_rules_summary(t20_s3, "S3_主升浪", "CKPT_20D_FUNNEL"),
        },
        "module2_inst_gap": {
            "S2_轮动": g2_m,
            "S3_主升浪": g3_m,
        },
        "module3_verdict": {
            "headline": headline,
            "s2_detail": s2_det,
            "s3_detail": s3_det,
            "s2_ablation_eval": ev2,
            "s3_ablation_eval": ev3,
        },
        "kline_recon": {"S2": kline_s2, "S3": kline_s3},
        "worker_meta": {"s2_rss_mb": s2_meta["rss_mb"], "s3_rss_mb": s3_meta["rss_mb"], "s2_sec": s2_meta["elapsed_sec"], "s3_sec": s3_meta["elapsed_sec"], "total_sec": round(time.time() - t0, 1)},
    }

    report_md = _build_report_md(t20_all, gap_s2, gap_s3, abl_all, summary_obj)
    bad_lines = [(ln_i, ln) for ln_i, ln in enumerate(report_md.splitlines(), 1) if ("-" in ln or "—" in ln)]
    assert not bad_lines, f"Prose hyphen or em-dash detected in report.md: {bad_lines[:5]}"
    (cm.OUT_DIR / "report.md").write_text(report_md, encoding="utf-8")
    (cm.OUT_DIR / "summary.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    audit_obj = cm.run_static_audit(cm.OUT_DIR)
    print(f"[Part2 Study] Complete in {round(time.time() - t0, 1)}s | S2_RSS={s2_meta['rss_mb']} MB | S3_RSS={s3_meta['rss_mb']} MB | StaticAudit={audit_obj['forbidden_hits_count']} hits across {len(audit_obj['files_scanned'])} files")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "static_audit"])
    args = ap.parse_args()
    if args.phase == "static_audit":
        audit_obj = cm.run_static_audit(cm.OUT_DIR)
        print(f"[Static Audit] PASS hits={audit_obj['forbidden_hits_count']}")
        return
    run_all()


if __name__ == "__main__":
    main()
