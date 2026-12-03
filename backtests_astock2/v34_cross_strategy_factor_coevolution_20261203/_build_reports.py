#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Generate symmetric Chinese report.md for track_e3_coev (20cm 补涨) and track_e2_coev (缩量二波)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent


def _f(m: dict[str, Any], k: str = "mult", suf: str = "x") -> str:
    if not m or k not in m:
        return "无"
    v = m[k]
    return f"{v}{suf}" if v is not None else "无"


def _row_cmp(name: str, bm: str, is_m: dict, val_m: dict, vt_m: dict, y26_m: dict, full_m: dict) -> str:
    ex = full_m.get("excess_csi300_pct", full_m.get("excess_csi300_pp", 0.0))
    return (
        f"| {name} | {bm} | {_f(is_m)} (n={is_m.get('n','-')}, WR={is_m.get('wr_pct','-')}%)"
        f" | {_f(val_m)} (WR={val_m.get('wr_pct','-')}%)"
        f" | {_f(vt_m)} (n={vt_m.get('n','-')}, WR={vt_m.get('wr_pct','-')}%)"
        f" | {_f(y26_m)} | {_f(full_m)} | {_f(full_m,'ex3_mult')} | {_f(full_m,'mdd_pct','%')}"
        f" | {_f(full_m,'calmar','')} | {ex:+.1f}% |"
    )


def _fmt_mono(title: str, mo: dict[str, Any]) -> str:
    lines = [f"#### {title}（Spearman = `{mo.get('spearman')}` | 逐行 = `{mo.get('row_spearman')}`）\n",
             "| 分数档位 | 样本数 n | 5日均收益 | 5日中位数收益 | 5日胜率 WR |",
             "|---|---:|---:|---:|---:|"]
    for b in ("<50", "50-60", "60-70", "70-80", "80-90", ">=90"):
        d = mo.get("bins", {}).get(b, {})
        lines.append(f"| {b} | {d.get('n',0)} | {d.get('mean_ret_pct',0):+.3f}% | {d.get('med_ret_pct',0):+.3f}% | {d.get('wr_pct',0):.2f}% |")
    return "\n".join(lines)


def _find_flips(df_s: pd.DataFrame) -> list[str]:
    out = []
    for fac, g in df_s.groupby("factor", sort=False):
        hi, lo = g.loc[g["ic"].idxmax()], g.loc[g["ic"].idxmin()]
        if hi["ic"] > 0.01 and lo["ic"] < -0.01:
            out.append(f"| `{fac}` | {hi['slice']} (`{hi['ic']:+.4f}`, n={int(hi['n'])}) | {lo['slice']} (`{lo['ic']:+.4f}`, n={int(lo['n'])}) | 强正负抵消翻转 |")
    return out


def build_track(track_dir: Path, prefix: str, cn_name: str, prim_label: str) -> dict[str, Any]:
    sm = json.loads((track_dir / "summary.json").read_text(encoding="utf-8"))
    sh = json.loads((ROOT / "shared_factor_summary.json").read_text(encoding="utf-8"))
    atlas = pd.read_csv(track_dir / "factor_atlas_200plus.csv")
    pruned = pd.read_csv(track_dir / "collinearity_pruned.csv")
    slicing = pd.read_csv(track_dir / "structure_slicing_is.csv")
    ab_pn = pd.read_csv(track_dir / "ablation_pos_neg_inter.csv")
    is_eod_primary = sm.get("primary_mode", "EOD") == "EOD"

    pe, po = sm["pure_eod"]["30bps"], sm["pure_t1o"]["30bps"]
    ie, io = sm["inst_eod"]["30bps"], sm["inst_t1o"]["30bps"]
    pm_dict = pe if is_eod_primary else po
    ri, rv = sm["baselines_ref"]["is_val"], sm["baselines_ref"]["vault"]

    n_kept = int((pruned["status"] == "KEPT").sum())
    n_pos = int((atlas["direction"] == "POS").sum())
    n_neg = int((atlas["direction"] == "REV_TRAP").sum())
    flips = _find_flips(slicing)

    # Conclusion block
    lines = [
        f"# 「{cn_name}」六策略因子互哺协同演化总报告（`2021-01-04` 至 `{sm['data_as_of_date']}`）\n",
        "> **并列策略体系**：**政策**、**轮动**、**主升浪**、**20cm 补涨**、**缩量二波**、**美股映射**。",
        f"> **合规审计（`0` 违规）**：`PE/PB/PS/ROE/ROA/EPS/FCF`/三表/业绩预告 = 0`；零 `yfinance`；SQLite `?mode=ro`；`100%` 打分制（禁硬切）；"
        f"单仓 `100%` 复利日等权；`2024-12-31` 物理截断最大偏差 = `{sm['truncation_20241231']['max_abs_diff']}`（峰值 RSS = `{sm['truncation_20241231']['rss_mb']} MB`）。\n",
        "## 一、核心总结论\n",
        f"- **纯无持仓全打分主战线（`{prim_label}`）**：FULL `2021-01-04` 至 `{sm['data_as_of_date']}` = **`{pm_dict['FULL_21_26']['mult']}x`**"
        f"（ex3 = `{pm_dict['FULL_21_26']['ex3_mult']}x`, WR = `{pm_dict['FULL_21_26']['wr_pct']}%`, MDD = `{pm_dict['FULL_21_26']['mdd_pct']}%`, 沪深300净超额 = `{pm_dict['FULL_21_26']['excess_csi300_pct']:+.1f}%`），"
        f"其中 IS = `{pm_dict['IS']['mult']}x`，VAL ex924 = `{pm_dict['VAL_EX924']['mult']}x`，**VAULT 盲测 = `{pm_dict['VAULT']['mult']}x`（n={pm_dict['VAULT']['n']}, WR={pm_dict['VAULT']['wr_pct']}%, 沪深300超额={pm_dict['VAULT']['excess_csi300_pct']:+.1f}%）**。",
        f"- **含合法持仓人数互哺版（白名单引入政策/轮动同源 `fund_cnt` + `top50_pm`）**：14:55 EOD FULL = `{ie['FULL_21_26']['mult']}x`（VAULT = `{ie['VAULT']['mult']}x`），"
        f"T+1 09:25 FULL = `{io['FULL_21_26']['mult']}x`（**VAULT = `{io['VAULT']['mult']}x`**）。",
        f"- **海选因子库**：共享母库 `{sh['n_shared_factors']}` 因子（纯零持仓 `{sh['n_pure_zero_holdings_factors']}` + 合法机构持仓人数 `{sh['n_whitelisted_v33_inst_chip_factors']}`），"
        f"本赛道海选 `{len(atlas)}` 个唯一因子（正向 `{n_pos}` / 反指 `{n_neg}`），`|r| <= 0.65` 去共线后保留 `{n_kept}` 个独立因子。\n",
        "## 二、四形态核心战绩总表（30 bps · IS / VAL_EX924 / VAULT / Y2026 / FULL）\n",
        "| 版本 | 买点 | IS (`21至23`) | VAL ex924 (`24至25H1`) | VAULT (`25H2至今`) | Y2026 | FULL | ex3 | MDD | Calmar | 沪深300超额 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, rk, bm_c in [
        ("原版基线(含禁配参考)", f"{prefix}_ORIG_EOD", "14:55 EOD"),
        ("剥财务残血版", f"{prefix}_CRIPPLED_EOD", "14:55 EOD"),
        ("原版基线(含禁配参考)", f"{prefix}_ORIG_T1O", "T+1 09:25"),
        ("剥财务残血版", f"{prefix}_CRIPPLED_T1O", "T+1 09:25"),
    ]:
        a, b = ri[rk]["30bps"], rv[rk]["30bps"]
        lines.append(_row_cmp(label, bm_c, a["IS"], a["VAL_EX924"], b["VAULT"], b["Y2026"], b["FULL_21_26"]))
    for label, d, bm_c in [
        ("纯无持仓互哺全打分版", pe, "14:55 EOD"),
        ("纯无持仓互哺全打分版", po, "T+1 09:25"),
        ("含合法持仓人数互哺版", ie, "14:55 EOD"),
        ("含合法持仓人数互哺版", io, "T+1 09:25"),
    ]:
        lines.append(_row_cmp(label, bm_c, d["IS"], d["VAL_EX924"], d["VAULT"], d["Y2026"], d["FULL_21_26"]))

    # Friction table
    lines.extend(["\n## 三、D15 三档摩擦矩阵（30 / 50 / 120 bps）\n",
                  "| 版本与买点 | 摩擦 | IS | VAL ex924 | VAULT | FULL | FULL ex3 | FULL MDD |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for nm, blk in [("纯无持仓 14:55 EOD", sm["pure_eod"]), ("纯无持仓 T+1 09:25", sm["pure_t1o"]),
                    ("+合法持仓人数 14:55 EOD", sm["inst_eod"]), ("+合法持仓人数 T+1 09:25", sm["inst_t1o"])]:
        for bp in ("30bps", "50bps", "120bps"):
            m = blk[bp]
            lines.append(f"| {nm} | {bp} | {m['IS']['mult']}x | {m['VAL_EX924']['mult']}x | {m['VAULT']['mult']}x | {m['FULL_21_26']['mult']}x | {m['FULL_21_26']['ex3_mult']}x | {m['FULL_21_26']['mdd_pct']}% |")

    # Rounds 1..10
    lines.extend(["\n## 四、Round 1 至 Round 10 定向演化台账\n",
                  "| Round | 手术主题 | 核心实测结果 |", "|---:|---|---|"])
    for r in sm["rounds"]:
        rn, rname = r["round"], r["name"]
        if rn == 1:
            msg = f"EOD IS=`{r['is_eod']['mult']}x` (WR={r['is_eod']['wr_pct']}%) | T+1 IS=`{r['is_t1o']['mult']}x` (WR={r['is_t1o']['wr_pct']}%)"
        elif rn == 2:
            msg = f"海选 `{r['n_atlas']}` 因子，IS 正交保留 `{r['n_ortho_kept']}` 个，发现 `{r['n_sign_flips']}` 项正反抵消翻转切片"
        elif rn == 3:
            msg = f"正向互哺 v1 (thr={r['thr']}): IS=`{r['is_eod']['mult']}x` | **VAL Checkpoint 1**=`{r['val_ex924']['mult']}x` (WR={r['val_ex924']['wr_pct']}%)"
        elif rn == 4:
            msg = f"等分位 q92 正反消融: 纯正=`{r['pos_only_q92']['mult']}x` vs 纯反指=`{r['neg_only_q92']['mult']}x` vs **完全体=`{r['full_q92']['mult']}x`**"
        elif rn == 5:
            msg = f"二阶交互+双买点: EOD IS=`{r['is_eod']['mult']}x` (n={r['is_eod']['n']}) | **T+1 IS=`{r['is_t1o']['mult']}x`** (n={r['is_t1o']['n']})"
        elif rn == 6:
            msg = f"卖点树 {r['best_ek_eod']}/{r['best_ek_t1o']}: EOD IS=`{r['is_eod']['mult']}x` VAL=`{r['val2_eod']['mult']}x` | T+1 IS=`{r['is_t1o']['mult']}x` VAL=`{r['val2_t1o']['mult']}x`"
        elif rn == 7:
            msg = f"纯打分板型/流动性校准: EOD IS=`{r['is_eod']['mult']}x` | T+1 IS=`{r['is_t1o']['mult']}x`"
        elif rn == 8:
            msg = f"生态护栏+合法持仓版: 纯EOD=`{r['is_eod']['mult']}x` T+1=`{r['is_t1o']['mult']}x` | +持仓 EOD=`{r['is_inst_eod']['mult']}x` T+1=`{r['is_inst_t1o']['mult']}x`"
        elif rn == 9:
            msg = f"IS 6档 Spearman=`{r['is_mono_spearman']}` | VAL3 纯EOD=`{r['val3_eod']['mult']}x` 纯T+1=`{r['val3_t1o']['mult']}x` | 参数冻结封板"
        else:
            msg = f"VAULT 终极盲测: 纯EOD=`{r['pure_eod_30bps']['VAULT']['mult']}x` 纯T+1=`{r['pure_t1o_30bps']['VAULT']['mult']}x` | +持仓 EOD=`{r['inst_eod_30bps']['VAULT']['mult']}x` T+1=`{r['inst_t1o_30bps']['VAULT']['mult']}x`"
        lines.append(f"| R{rn} | {rname} | {msg} |")

    # 3 Mandatory Deep Modules
    lines.append("\n## 五、三大深度互哺专项账单（反指排雷 · 结构拆分 · 二阶交互与 LOO 消融）\n")
    lines.extend(["### 5.1 反向排雷扣分项（全写入 0 至 100 分制负权重，禁硬切）\n",
                  "| 反指因子组合 | 机制来源 | 最大扣分权重 |", "|---|---|---:|"])
    for it in sm["scorecard"]["reverse_traps_negative"]:
        lines.append(f"| `{it['name']}` | {it['source']} | `{it['weight']:+.1f}` |")

    lines.extend(["\n#### IS 等分位正/反指消融实测（30 bps）\n",
                  "| 消融变体 | n | 倍数 | CAGR | 胜率 WR | MDD | ex3 倍数 | 沪深300超额 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in ab_pn.itertuples(index=False):
        lines.append(f"| `{r.variant}` | {int(r.n)} | {r.mult}x | {r.cagr_pct}% | {r.wr_pct}% | {r.mdd_pct}% | {r.ex3_mult}x | {r.excess_csi300_pct:+.1f}% |")

    lines.extend(["\n### 5.2 IS 结构拆分切片（识别跨策略正反抵消因子）\n",
                  "| 跨策略因子 | 最强正向切片 (IC) | 最强反向翻转切片 (IC) | 结论 |",
                  "|---|---|---|---|"])
    lines.extend(flips if flips else ["| 无明显跨切片正负翻转 | 全切片方向基本一致 | 全切片方向基本一致 | 稳定单向因子 |"])

    lines.extend(["\n### 5.3 二阶多因子交互项（均过 `|r| <= 0.65` 去共线筛选）\n",
                  "| 二阶交互项 | 互哺逻辑 | 满分权重 |", "|---|---|---:|"])
    for it in sm["scorecard"]["second_order_interactions"]:
        lines.append(f"| `{it['name']}` | {it['source']} | `+{it['weight']:.1f}` |")

    lines.extend(["\n#### 跨策略 LOO（留一法）支柱消融（2021 至 2026 全段 & VAULT · 30 bps）\n",
                  "| 消融分支 | FULL 21至26 倍数 | FULL 胜率 | FULL ex3 | VAULT 倍数 | VAULT 胜率 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for r in sm["loo_ablation"]:
        mf, mv = r["full_21_26"], r["vault"]
        lines.append(f"| `{r['ablation']}` | {mf['mult']}x | {mf['wr_pct']}% | {mf['ex3_mult']}x | {mv['mult']}x | {mv['wr_pct']}% |")

    # Monotonicity
    lines.append("\n## 六、0 至 100 分制 6 档单调性阶梯验证（IS 与 VAULT）\n")
    lines.append(_fmt_mono("IS (2021 至 2023) 纯无持仓版", sm["monotonicity"]["IS"]))
    lines.append("")
    lines.append(_fmt_mono("VAULT (2025-07-01 至今) 纯无持仓版", sm["monotonicity"]["VAULT"]))
    lines.append("")
    lines.append(_fmt_mono("VAULT (2025-07-01 至今) 含合法持仓人数互哺版", sm["monotonicity"]["VAULT_plus_InstHold"]))

    # Plateau, V3.3 overlap, truncation, VAULT audit
    lines.extend(["\n## 七、参数稳健性、`V3.3` 空仓日互补与实盘审计\n",
                  "### 7.1 IS+VAL ex924 `±20%` 七点邻域高原（无孤岛尖峰）\n",
                  "| 邻域扰动 | 14:55 EOD 倍数 | 14:55 EOD 胜率 | T+1 09:25 倍数 | T+1 09:25 胜率 |",
                  "|---|---:|---:|---:|---:|"])
    for pt in sm["frozen_params"]["perturbs_is_val_ex924"]:
        e, o = pt["is_val_ex924_eod"], pt["is_val_ex924_t1o"]
        lines.append(f"| `{pt['label']}` | {e['mult']}x | {e['wr_pct']}% | {o['mult']}x | {o['wr_pct']}% |")

    v3o, vt_a, trk = sm["v33_cash_overlap"], sm["vault_audit"], sm["truncation_20241231"]
    lines.extend([
        "\n### 7.2 政策/轮动/主升浪（`V3.3 Mode B`）空仓日互补与物理截断验真\n",
        f"- **`V3.3 Mode B` 空仓互补**：母策略全部 `{v3o['v33_total_days']}` 交易日中有 `{v3o['v33_cash_days']}` 天空仓（占比 `{v3o['v33_cash_pct']}%`）；本赛道全部 `{v3o['n_trades_total']}` 笔交易中，**`{v3o['n_trades_on_v33_cash_days']}` 笔（`{v3o['pct_trades_on_v33_cash_days']}%`）落在母策略空仓日**，空仓日胜率 `{v3o['cash_day_trades_wr_pct']}%`、单笔均收益 `{v3o['cash_day_trades_avg_pct']:+.3f}%`；VAULT 区间 `{v3o['vault_n_trades']}` 笔中有 `{v3o['vault_n_on_v33_cash']}` 笔（`{v3o['vault_pct_on_v33_cash']}%`）落在空仓窗口。",
        f"- **因果物理截断审计（`2024-12-31`, `use_cache=False`）**：独立子进程重算 `{trk['n_checked_cols']}` 个公共与机构因子，最大绝对偏差 = **`{trk['max_abs_diff']}`**（非零列 `{trk['n_nonzero_diff_cols']}` 个，峰值 RSS = `{trk['rss_mb']} MB`，状态 `{trk['status']}`）。",
        f"- **VAULT 实盘顺序与极值核查**：`causal_order_ok={vt_a['causal_order_ok']}`、`prices_ok={vt_a['prices_ok']}`、`vault_n={vt_a['vault_n']}`。\n",
        "| 极值类型 | 信号日 | 买入日 | 卖出日 | 代码 | 买价 | 卖价 | 净收益 | 退出原因 |",
        "|---|---|---|---|---|---:|---:|---:|---|",
    ])
    for tag, arr in [("TOP5", vt_a["vault_top5"]), ("BOT5", vt_a["vault_bot5"])]:
        for t in arr:
            lines.append(f"| {tag} | {t['sig_date']} | {t['entry_date']} | {t['exit_date']} | {t['ticker']} | {t['p_in']:.2f} | {t['p_ex']:.2f} | {t['net_ret']*100:+.2f}% | {t['exit_reason']} |")

    out_path = track_dir / "report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "track": cn_name, "atlas": len(atlas), "kept": n_kept, "flips": len(flips),
        "pure_eod_full": pe["FULL_21_26"]["mult"], "pure_eod_vault": pe["VAULT"]["mult"],
        "pure_t1o_full": po["FULL_21_26"]["mult"], "pure_t1o_vault": po["VAULT"]["mult"],
        "inst_eod_full": ie["FULL_21_26"]["mult"], "inst_eod_vault": ie["VAULT"]["mult"],
        "inst_t1o_full": io["FULL_21_26"]["mult"], "inst_t1o_vault": io["VAULT"]["mult"],
        "v33_cash_pct": v3o["pct_trades_on_v33_cash_days"], "trunc_diff": trk["max_abs_diff"],
    }


if __name__ == "__main__":
    e3_res = build_track(ROOT / "track_e3_coev", "E3", "20cm 补涨", "14:55 EOD")
    e2_res = build_track(ROOT / "track_e2_coev", "E2", "缩量二波", "T+1 09:25")
    print(json.dumps({"e3": e3_res, "e2": e2_res}, ensure_ascii=False, indent=2))
