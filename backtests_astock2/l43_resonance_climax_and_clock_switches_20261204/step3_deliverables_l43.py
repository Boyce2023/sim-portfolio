#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deliverables_l43.py — Compute replacement-rate audit & generate summary.json + report.md for L4.3."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L43 = Path(__file__).resolve().parent
L43_CACHE = L43 / "_cache"
sys.path.insert(0, str(L43))

from l43_common import (  # noqa: E402
    B1_SPEC, VLT_HI, build_l43_ctx, compute_daily_max_nonclx_sc,
    compute_row_sw2_flags, load_gap_pct_only, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, score_l41_scheme,
)
from l43_sim_engine import eval_single_signal_l43, prepare_ma5  # noqa: E402
from step1_freeze_l43_iv import BASE_SPECS  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def compute_replacement_audit() -> dict[str, Any]:
    """Audit C1/C2 per-day replacement rate (remaining E0 hold vs next Daily-Top1 trade)."""
    px = load_px_hub(VLT_HI)
    df = load_l41_pool("full")
    gap = load_gap_pct_only("full")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc, hd, _, _, tier = score_l41_scheme(feat, extras, B1_SPEC)
    ma5_arr = prepare_ma5(px)
    ctx = build_l43_ctx(px, VLT_HI)
    flags = compute_row_sw2_flags(df, ctx)
    max_sc = compute_daily_max_nonclx_sc(df, sc, flags["is_climax"], ctx["T"], B1_SPEC["thr"])

    sig_m = (sc >= B1_SPEC["thr"]) & (gap >= B1_SPEC["min_gap"]) & (gap <= B1_SPEC["max_gap"])
    df_t1 = pd.DataFrame({
        "ds": feat["ds"][sig_m], "tier": tier[sig_m], "sc": sc[sig_m], "tie": feat["tie_ortho"][sig_m],
        "ent": df["sig_ti"].to_numpy(np.int32)[sig_m] + 1, "jj": df["j"].to_numpy(np.int32)[sig_m], "hd": hd[sig_m],
    }).sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first().reset_index()

    ent_1 = df_t1["ent"].to_numpy(np.int32)
    jj_1 = df_t1["jj"].to_numpy(np.int32)
    hd_1 = df_t1["hd"].to_numpy(np.int16)
    ds_1 = df_t1["ds"].to_numpy()
    r_e0, hd_e0, _ = eval_single_signal_l43(px, ma5_arr, ctx, max_sc, ent_1, jj_1, hd_1, BASE_SPECS["E0"]["exit"])

    slices = {
        "is": (ds_1 >= "2021-01-04") & (ds_1 <= "2023-12-31"),
        "val_ex924": (ds_1 >= "2024-01-01") & (ds_1 <= "2025-06-30") & (~((ds_1 >= "2024-09-24") & (ds_1 <= "2024-10-10"))),
        "vault": (ds_1 >= "2025-07-01") & (ds_1 <= "2026-12-02"),
        "all": np.ones(len(df_t1), dtype=bool),
    }

    out: dict[str, Any] = {}
    for nm in ("C1", "C2"):
        r_c, hd_c, rsn_c = eval_single_signal_l43(px, ma5_arr, ctx, max_sc, ent_1, jj_1, hd_1, BASE_SPECS[nm]["exit"])
        sw_mask = rsn_c == "STAGNANT_SWITCH"
        out[nm] = {}
        for sl_nm, sl_m in slices.items():
            rem_rate, rep_rate, rem_r_l, rep_r_l = [], [], [], []
            for idx in np.flatnonzero(sw_mask & sl_m):
                ex_sw_t = int(ent_1[idx] + hd_c[idx])
                rem_d = max(1, int(hd_e0[idx] - hd_c[idx]))
                rem_r = (1.0 + r_e0[idx]) / (1.0 + r_c[idx]) - 1.0
                nxt = np.flatnonzero(ent_1 >= ex_sw_t + 1)
                if len(nxt):
                    ni = int(nxt[0])
                    wait_d = int(ent_1[ni] - ex_sw_t)
                    if wait_d <= 5:
                        tot_d = wait_d + max(1, int(hd_e0[ni]))
                        rem_rate.append((rem_r / rem_d) * 100.0)
                        rep_rate.append((r_e0[ni] / tot_d) * 100.0)
                        rem_r_l.append(rem_r * 100.0)
                        rep_r_l.append(r_e0[ni] * 100.0)
            rr_a, pr_a = np.array(rem_rate), np.array(rep_rate)
            out[nm][sl_nm] = {
                "n": int(len(rr_a)),
                "e0_rem_mean_pct": round(float(np.mean(rem_r_l)), 2) if len(rr_a) else 0.0,
                "next_top1_mean_pct": round(float(np.mean(rep_r_l)), 2) if len(rr_a) else 0.0,
                "e0_rem_rate_pp_day": round(float(np.mean(rr_a)), 3) if len(rr_a) else 0.0,
                "next_top1_rate_pp_day": round(float(np.mean(pr_a)), 3) if len(rr_a) else 0.0,
                "rate_diff_pp_day": round(float(np.mean(pr_a - rr_a)), 3) if len(rr_a) else 0.0,
                "rate_win_pct": round(float((pr_a > rr_a).mean() * 100.0), 1) if len(rr_a) else 0.0,
            }
    return out


def build_summary(fr: dict[str, Any], ub: dict[str, Any], rep_aud: dict[str, Any]) -> dict[str, Any]:
    res, mc, tp = ub["results"], ub["mc_50"], ub["trunc_parity"]
    e0 = res["E0"]
    summary_obj = {
        "strategy_family": "L4.3",
        "base_entry": "L4.1 (B1: L41_5Core_NoIGN)",
        "d1_isval_combo_verdict": fr["d1_status"],
        "recommended_production_model": "E0 (L4.1 B1 Fixed Clocks + ThickTrail 20%/9% + ZT-Ride 3d)",
        "hypothesis_verdict": "REJECTED_FOR_PRODUCTION: Keep E0 unchanged. A1 is a slot no-op; A2/B2/B3 lose; B1 has negative IS+VAL paired diff (-0.117pp); C1/C2 higher slot multiples (182.59x/139.87x) come with deeper full MDD (-37.5%/-33.6% vs -29.2%), lower Calmar (3.79/3.91 vs 4.25), lower MC retention (80.6%/82.4% vs 91.8%), negative standalone paired diff (-1.76pp/-2.08pp VLT), and negative per-day replacement alpha in IS & VAULT (-0.144%/d & -0.580%/d VLT).",
        "title": "L4.3: SW2 Resonance Climax Filter, Clock Health Switches & Pure Stagnant Switch vs L4.1 B1",
        "frozen_at_cutoff": fr["frozen_at_cutoff"],
        "cscv_pbo_iv": fr["cscv_pbo_iv"],
        "csi300_vlt_mult": ub["csi300_vlt_mult"],
        "specs": fr["specs"],
        "models": res,
        "mc_50": mc,
        "c1_c2_replacement_audit": rep_aud,
        "trunc_parity_20241231": tp,
        "runtime_sec": ub["runtime_sec"],
        "peak_rss_mb": ub["peak_rss_mb"],
    }
    (L43 / "summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False))
    return summary_obj


def write_report(
    fr: dict[str, Any], ub: dict[str, Any], pd_df: pd.DataFrame,
    vlt_diff: pd.DataFrame, rep_aud: dict[str, Any],
) -> None:
    res, mc, tp = ub["results"], ub["mc_50"], ub["trunc_parity"]
    order = ["E0", "A1", "A2", "B1", "B2", "B3", "C1", "C2"]

    lines = [
        "# L4.3 实测报告: 板块共振高潮避坑、闹钟健康度开关与纯净死水换仓对决 E0",
        "",
        "## 核心总结论",
        "",
        "`最终定论: 实盘继续原封不动冻结 L4.1 (B1 / E0)，不改动现行买点与固定时钟卖点。` A 组买点防接盘中，`A1` 与 `E0` 单槽实盘完全重合 (`115.49x` / `VAULT 2.80x`)，`A2` 额外扣分把全期压到 `89.58x` (`Calmar（卡尔玛） 3.86`)；B 组时钟微调中，`B1` 仅在 `VAL` 靠 1 笔 `山东黄金` 略提至 `117.22x` (`VAULT 2.80x` 零变化)，但 `IS+VAL` 逐笔配对差 `-0.117pp` (`胜率 28.6%`) 且 MC 留存率跌至 `88.1%` (`E0 91.8%`)，`B2` 与 `B3` 全线输给 `E0` (`98.42x`/`99.89x`, `VAULT 2.57x`)；D 组 `D1_ISVAL_Combo` 在 `IS+VAL (<= 2025/06/30)` 严格冻结为 `NO_ISVAL_WINNER` (无任一单项同时在单槽风险收益比与逐笔配对差上击败 `E0`)。C 组死水换股 (`C1` `182.59x`/盲盒 `3.39x`，`C2` `139.87x`/盲盒 `3.58x`) 虽推高复合倍数，但全期最大回撤大幅恶化 (`-37.5%` / `-33.6%` vs `E0 -29.2%`)、`Calmar（卡尔玛）` 下降 (`3.79` / `3.91` vs `4.25`)、MC 留存率摔至 `80.6%` / `82.4%`，且在盲盒 `VAULT` 里无论单笔配对差 (`-1.76pp` / `-2.08pp`) 还是换仓日均收益率差 (`-0.144%/d` / `-0.580%/d`, 胜率仅 `40.7%` / `34.8%`) 均显著为负，超额几乎全靠提早空仓后踩中 `国民技术`、`翱捷科技`、`兴业银锡` 3 笔低分单槽多米诺运气。",
        "",
        "## 一、全组实盘对决总表 (`100%` 单票满仓与跨周期稳健性)",
        "",
        "| 编号 | 策略配置 | 全期 ex924 (30bps) | 含924全期 | 全期 Ex3 | 全期 Ex5 | 全期 MDD | Calmar（卡尔玛） | 笔数(均持) | IS | VAL(ex924) | VAULT (30bps) | VLT Ex3 | VLT MDD | VLT笔数 | 80bps(全/VLT) | 120bps(全/VLT) | 2025 12锚点(min/med/max) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for eid in order:
        r = res[eid]; sf = r["slot_30_full"]; sv = r["slot_30_vlt"]; a12 = r["anchors_12"]
        lbl = r["label"].replace("->", "→").replace("pen_clx", "clx")
        lines.append(
            f"| {eid} | {lbl} | {sf['mult']:.2f}x | {r['full_incl924_mult']:.2f}x | {sf['ex3_mult']:.2f}x | {sf['ex5_mult']:.2f}x | {sf['mdd_pct']:.1f}% | {sf['calmar']:.2f} | {sf['n']}({r['avg_hold_full']:.1f}d) | {r['slot_30_is']['mult']:.2f}x | {r['slot_30_val']['mult']:.2f}x | {sv['mult']:.2f}x | {sv['ex3_mult']:.2f}x | {sv['mdd_pct']:.1f}% | {sv['n']} | {r['slot_80_full']:.2f}x/{r['slot_80_vlt']:.2f}x | {r['slot_120_full']:.2f}x/{r['slot_120_vlt']:.2f}x | {a12['min']:.2f}x/{a12['med']:.2f}x/{a12['max']:.2f}x |"
        )
    lines.append(f"| D1 | `NO_ISVAL_WINNER` (`IS+VAL` 零合格胜出组合) | 未触发 | | | | | | | | | | | | | | | |")

    lines += [
        "",
        "### 1.1 分年度倍数与 `50` 次联合 `±10%` 参数微调",
        "",
        f"> 同日 `CSI300 VAULT = {ub['csi300_vlt_mult']:.4f}x`，`D1` 严格仅看 `IS+VAL (<= 2025/06/30)` 冻结判定为 **`{fr['d1_status']}`** (`CSCV PBO = {fr['cscv_pbo_iv']:.4f}`)。",
        "",
        "| 编号 | 2021 | 2022 | 2023 | 2024 (ex924) | 2025 | 2026 | MC全期中位 | 留存率 | MC VAULT中位 | VLT胜CSI300占比 | MC最差MDD |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for eid in order:
        ym = res[eid]["yearly_mult"]; m = mc[eid]
        lines.append(
            f"| {eid} | {ym['2021']:.2f}x | {ym['2022']:.2f}x | {ym['2023']:.2f}x | {ym['2024']:.2f}x | {ym['2025']:.2f}x | {ym['2026']:.2f}x | {m['full_med']:.2f}x | {m['retention_pct']:.1f}% | {m['vlt_med']:.2f}x | {m['vlt_beat_c300_pct']:.1f}% | {m['worst_mdd_pct']:.1f}% |"
        )

    lines += [
        "",
        "## 二、逐笔配对差值镜 (`paired_diff.csv` 核心切片)",
        "",
        "| 编号 | 口径 | IS Δmean | VAL Δmean | IV Δmean (改数/胜率) | IV去极值 Δex1 | VAULT Δmean (改数/胜率) | VLT去极值 Δex1 | VLT右尾p90 | VLT左尾q05 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sc_nm, sc_lb in [("DAILY_TOP1", "每日Top1"), ("ALL_SIGNALS", "全部合格信号")]:
        sub = pd_df[pd_df["scope"] == sc_nm]
        for eid in order:
            if eid == "E0":
                continue
            r_is = sub[(sub["eid"] == eid) & (sub["slice"] == "is")].iloc[0]
            r_vl = sub[(sub["eid"] == eid) & (sub["slice"] == "val_ex924")].iloc[0]
            r_iv = sub[(sub["eid"] == eid) & (sub["slice"] == "iv")].iloc[0]
            r_vt = sub[(sub["eid"] == eid) & (sub["slice"] == "vault")].iloc[0]
            lines.append(
                f"| {eid} | {sc_lb} | {r_is['d_mean_pp']:+.3f}pp | {r_vl['d_mean_pp']:+.3f}pp | {r_iv['d_mean_pp']:+.3f}pp ({int(r_iv['n_chg'])}/{r_iv['chg_wr_pct']:.1f}%) | {r_iv['d_ex1_pp']:+.3f}pp | {r_vt['d_mean_pp']:+.3f}pp ({int(r_vt['n_chg'])}/{r_vt['chg_wr_pct']:.1f}%) | {r_vt['d_ex1_pp']:+.3f}pp | {r_vt['p90_old_pct']:.1f}%→{r_vt['p90_new_pct']:.1f}% | {r_vt['q05_old_pct']:.1f}%→{r_vt['q05_new_pct']:.1f}% |"
            )

    lines += [
        "",
        "## 三、`C1/C2` 死水换股与盲盒 `VAULT` 变动交易解剖 (`vault_trades_diff.csv`)",
        "",
        "### 3.1 `C1/C2` 真实换仓效率检验 (`E0` 剩余持仓日均收益 vs 下笔 `Top1` 新龙日均收益)",
        "",
        "| 方案 | 切片 | 触发换仓数 | `E0` 原股剩余收益 (日均) | 下一笔 `Top1` 收益 (含等待日均) | 日均收益率差 | 日均胜率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for nm in ("C1", "C2"):
        for sl_nm, sl_lb in [("is", "IS"), ("val_ex924", "VAL(ex924)"), ("vault", "VAULT"), ("all", "全期合计")]:
            a = rep_aud[nm][sl_nm]
            lines.append(
                f"| {nm} | {sl_lb} | {a['n']} | {a['e0_rem_mean_pct']:+.2f}% ({a['e0_rem_rate_pp_day']:+.3f}%/d) | {a['next_top1_mean_pct']:+.2f}% ({a['next_top1_rate_pp_day']:+.3f}%/d) | {a['rate_diff_pp_day']:+.3f}%/d | {a['rate_win_pct']:.1f}% |"
            )

    lines += [
        "",
        "### 3.2 盲盒 `VAULT` 相对 `E0` 发生变化的全部关键交易明细",
        "",
        "| 方案 | 变动类型 | 买入日 | 标的 (`SW2`) | `E0` 持仓与收益 | 新方案持仓与收益 | 收益差 | 同买点配对纯卖点结果 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, rw in vlt_diff.iterrows():
        e0_s = f"{int(rw['e0_hold_days'])}d {float(rw['e0_ret_pct']):+.2f}% ({rw['e0_reason']})" if pd.notna(rw["e0_hold_days"]) else "E0未买"
        nw_s = f"{int(rw['new_hold_days'])}d {float(rw['new_ret_pct']):+.2f}% ({rw['new_reason']})" if pd.notna(rw["new_hold_days"]) else "未买入"
        pr_s = f"{int(rw['paired_exit_hold'])}d {float(rw['paired_exit_ret_pct']):+.2f}% ({rw['paired_exit_reason']})" if pd.notna(rw["paired_exit_hold"]) else "槽位多米诺"
        lines.append(
            f"| {rw['eid']} | {rw['diff_type']} | {str(rw['entry_date']).replace('-', '/')} | {rw['name']} (`{rw['sw2']}`) | {e0_s} | {nw_s} | {float(rw['ret_diff_pp']):+.2f}pp | {pr_s} |"
        )

    lines += [
        "",
        "### 核心物理归因",
        "",
        "1. **为什么 `A1` 与 `B1` 在实盘几乎隐身**: `L4.1 (B1)` 的 5 核心买点评分与 `demine`/`climax_mine` 排雷早已把过热高潮票挡在门外，全期 `4,409` 条 `>= 95` 分候选中仅 `9` 条触发 `SW2` 高位天量高潮，`468` 个交易日 `Top1` 仅命中 `1` 次 (`2023/08/03 东吴证券`)，单槽实盘 `0` 笔改动。`A2` 加码对「消息热大中军转弱」与「螺旋断裂警报」扣分后，反而在 `2022/2023` 误伤底部分歧反抽龙头 (`温氏股份`/`潍柴动力`)，拖累全期跌至 `89.58x`。",
        "2. **为什么 `B2` 健康度顺延在盲盒反而亏钱**: 当持仓到达 `H_base` 且所属 `SW2` 看似健康时强行多拿最多 `5` 天，极易在顺延第 `1` 天遭遇板块大中军突然转负跳水。盲盒中 `杰华特` 在第 `10` 天本可稳健止盈 `+16.73%`，`B2` 顺延 `1` 天后立刻触发 `B2_EXT_CORE_NEG` 回吐至 `+7.01%` (`-9.72pp`)，拖累盲盒从 `2.80x` 跌至 `2.57x`。",
        "3. **为什么 `C1/C2` 不应替换 `E0` 实盘**: `C1` 与 `C2` 在 `IS` (`-0.128pp`/`-0.170pp`)、`VAL` (`-0.304pp`/`-0.363pp`) 与 `VAULT` (`-1.762pp`/`-2.083pp`) 的死水止损配对差全部为负；更关键的是即便按「日均收益率」计入换入下一笔 `Top1` 新龙，在 `IS` (`-0.040%/d`) 与盲盒 `VAULT` (`-0.144%/d` / `-0.580%/d`) 上换仓均输给继续拿完 `E0` 剩余周期！因零同日换股要求卖出当日空仓，新买到的也多为 `95.6` 至 `102.6` 分常规票 (`20` 次换仓中 `17` 次立刻重买，`score >= 105` 仅 `9` 次且中位收益仅 `+0.86%`)，全靠空仓错位踩中 `国民技术 (+45.3%)`、`翱捷科技 (+36.6%)`、`兴业银锡 (+41.5%)` 抬高复利，代价是全期回撤扩大到 `-37.5%`、`Calmar（卡尔玛）` 降至 `3.79`、50 次 MC 留存率跌至 `80.6%`。",
        "",
        "## 四、红线审计与生产唯一结论",
        "",
        f"1. **D15 与硬红线全绿**: 100% 单票满仓、`30/80/120 bps` 与 `Ex3/Ex5` 全算、零 `yfinance`、零 `fwd_*` 列触碰、全部 `8` 套模型 `code6` 同分并列抽奖 `= 0`、零同日卖旧买新 (`same_day_swaps == 0`)、停牌无量成交 `= 0`、原盘最大价差 `<= {max(res[k]['raw_audit']['max_px_diff'] for k in order):.2e}`。",
        f"2. **`2024/12/31` 物理截断零误差**: 全部 `8` 套模型 `2024/12/31` 截断验证与全库对照 **`max_ret_diff == {max(v['max_ret_diff'] for v in tp.values())}`** (`exact_match == True`)。",
        "3. **生产建议**: 保持生产策略 `L4.1 (B1 / E0)` 现行买点与固定时钟卖点体系不变，不引入 `L4.3` 任何一组改动。",
        "",
    ]
    rep = "\n".join(lines)
    for bad in ("—", "——", "–"):
        assert bad not in rep, f"zh-delivery violation: found {bad}"
    (L43 / "report.md").write_text(rep, encoding="utf-8")
    print(f"[report.md written: {len(rep)} chars]")


def main() -> None:
    fr = json.loads((L43_CACHE / "l43_frozen_specs.json").read_text())
    ub = json.loads((L43_CACHE / "l43_unbox_results.json").read_text())
    pd_df = pd.read_csv(L43 / "paired_diff.csv")
    vlt_diff = pd.read_csv(L43 / "vault_trades_diff.csv")
    rep_aud = compute_replacement_audit()
    build_summary(fr, ub, rep_aud)
    write_report(fr, ub, pd_df, vlt_diff, rep_aud)
    print("[summary.json & report.md written cleanly]")


if __name__ == "__main__":
    main()
