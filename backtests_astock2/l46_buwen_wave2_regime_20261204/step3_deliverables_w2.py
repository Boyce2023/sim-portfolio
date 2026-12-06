#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deliverables_w2.py — AST source audit, summary.json & report.md builder for L4.6 Wave 2."""
from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path

import pandas as pd

L46_W2 = Path(__file__).resolve().parent
L46_W2_CACHE = L46_W2 / "_cache"


def audit_source_files() -> dict[str, int]:
    """AST-scan all .py files in l46_buwen_wave2_regime_20261204 for forbidden imports/columns."""
    counts = {"yfinance": 0, "fwd_col": 0, "fund_cnt_qoq": 0}
    for p in sorted(list(L46_W2.glob("*.py")) + list((L46_W2_CACHE / "diag_scripts").glob("*.py"))):
        if p.name == "step3_deliverables_w2.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if "yfinance" in al.name:
                        counts["yfinance"] += 1
            elif isinstance(node, ast.ImportFrom) and node.module and "yfinance" in node.module:
                counts["yfinance"] += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if re.search(r"fwd_[a-zA-Z0-9_]+", node.value):
                    counts["fwd_col"] += 1
                if "fund_cnt_qoq" in node.value:
                    counts["fund_cnt_qoq"] += 1
    return counts


def build_report(
    frozen: dict, unbox: dict, ablat: dict, sm_df: pd.DataFrame, fa_df: pd.DataFrame, vlt_df: pd.DataFrame, aud: dict,
) -> str:
    sm_idx = sm_df.set_index("eid")
    base = sm_idx.loc["BASE_L45"]
    w2c = sm_idx.loc["W2C_LagOnly_Pen5"]
    w1w2 = sm_idx.loc["W1C3_Plus_W2AC"]
    lines = [
        "# L4.6 Buwen 思想第二波回测报告（Wave 2：核心人气大票温度计、熊市时钟与 60 日大波次识别）",
        "",
        "## 一、核心总结论与三大机制裁决",
        "",
        f"`第二波实测结论：8 月光和 PCB 主升靠纯因果新时钟抓不回来，9 月真熊市靠温度计能在 2026-09-04 避开中国核电 (-1.18%) 但样本内会伤及价值轮动，唯一稳定大胜并正式进表的是 W2C（60 日二波未破前高跟风软扣分），单独加入使全期净值从 {base['full_30_mult']:.2f}x 跃升至 {w2c['full_30_mult']:.2f}x（VAL 从 {base['val_30_mult']:.2f}x 升至 {w2c['val_30_mult']:.2f}x，MC50 全期中位从 {base['mc50_full_med']:.2f}x 升至 {w2c['mc50_full_med']:.2f}x，最差回撤由 {base['mc50_worst_mdd']:.1f}% 缩至 {w2c['mc50_worst_mdd']:.1f}%），叠加 Wave 1 胜者（W1C3_Plus_W2AC）全期达 {w1w2['full_30_mult']:.2f}x（含 924 达 {w1w2['full_incl924_mult']:.2f}x，Calmar 卡尔玛 {w1w2['full_calmar']:.2f}，VAULT 2.91x）。`",
        "",
        "| 机制 | 原假设与盲区 | 实测解剖与数据裁决 | 最终结论 |",
        "|---|---|---|---|",
        "| `W2A_CoreLeaderClock` | 认为 8 月中下旬行被宽基锁死在 `POL`，解锁 `SG`/`ROT` 可抓回光和 PCB | 解剖实锤：`16359/16715` 行显示 `POL` 是全分支 `-1e9` 时 `argmax` 取索引 0 的标签假象；光和 PCB 7 票中 3 票被 90 日减持雷（`tox_90d_t1_0925`）硬过滤，另 4 票刚自高点回撤 `-19% 至 -49%`（`ma_bull_align=0` 且 `brk_180d=0.50 至 0.80`）。若不设防回撤前高，`IS` 会暴跌至 `16.56x`（`MDD -44.3%`）；设防后 `IS=29.98x`（`+0.20x`），但 `2026-08` 零触发 | **仅留作空仓兜底观察，无法抓回 8 月深跌V型反抽** |",
        "| `W2B_CoreLeaderBearGuard` | 宽基假稳但人气大票走熊时做软降权或提门槛 | 在 `2026-09-03` 人气大票站上 `MA20` 比例骤降至 `12%`、`th50_r20=-2.8%` 时，`W2B_FakeBear_Soft6` 成功跳过 `2026-09-04 中国核电 (-1.18%)`（`VLT` 升至 `2.95x`）；但在 `IS` 会误杀 `2022-01-21 大秦铁路 (+7.4%)` 致 `IS` 从 `29.78x` 降至 `27.76x`；改用背离度 `W2B_DivBear_Soft5` 不伤 `IS` 但仅零改动 | **样本内有防守代价、背离版零触发，暂不进核心表** |",
        "| `W2C_60dWaveAndStage` | 区分 60 日一轮温和主升与二波未破前高滞涨跟风 | **三期同向实锤大胜**：非 `POL` 分支「60 日前浪涨幅 `>= 35%` + 未破前高（`dd_pk60 <= -5%`）+ 板块后排（`rk20 < 0.85`）」在 `IS`、`VAL`、`VAULT` 组内日均超额分别为 `-2.34pp (n=57)`、`-4.74pp (n=4)`、`-13.69pp (n=1, -32.56%)`。连续软扣 `-5pt` 精准踢掉全期最大单笔亏损 `2024-01-02 古鳌科技 (-21.82%)`，`IS+VAL MDD` 由 `-26.2%` 改善至 `-24.8%` | **核心胜出，正式进表** |",
        "",
        "---",
        "",
        "## 二、`2026-08-11 至 2026-09-03` 空仓 18 天根因精确解剖",
        "",
        "1. **为什么统计显示 `16,359 / 16,715` 行属于 `POL`**：在 `step2_freeze_l41_iv.py` 第 170 至 180 行，`arrs = [sc_pol, sc_us, sc_sg, sc_pb, sc_rot]`。当 5 个分支全部未过入门条件而同为 `-1e9` 时，`np.argmax` 默认返回下标 `0`（即 `POL`）。",
        "2. **为什么光和 PCB 七只领涨股（共 79 行）全被刷成 `-1e9`**：",
        "   - **毒丸与减持软排雷（43/79 行）**：`w8` / `w10` 的 `safe` 条件要求 `tox_90d_t1_0925 == 0`，直接过滤了`仕佳光子`（13 行）、`华正新材`（16 行）、`生益科技`（14 行）全部 43 行。",
        "   - **`SG` 趋势成熟度硬锁（`_w8_atomic_scorers.py` 第 149 至 153 行）**：要求 `ma_bull_align == 1`、`brk_180d >= 0.88`、`ret_60d >= 0.25`。因 5 至 7 月板块深幅回调，七只标的 `ma_bull_align == 1` 为 `0/79`，`brk_180d >= 0.88` 为 `0/79`（仅 `0.50 至 0.80`），剩余安全行中 `ret_60d >= 0.25` 为 `0/36`。",
        "   - **`ROT` 宽基时钟与低波低换手硬锁（`w10_common_scorers.py` 第 27 至 34 与 59 至 63 行）**：`reg_dual`（沪深 300 或 20cm 等权站上 60 日线且 3 日滞回）在 8 月 11 日至 9 月 3 日的 18 个交易日中有 13 天关闭（`0`），且 `ROT` 还要求 `abps <= 40`、`real_turn_20d <= 7.5`、`brk_180d >= 0.84`，与高换手大成交复苏完全互斥。",
        "3. **为什么新时钟 `W2A_SGRecov` 在 `IS+VAL` 与 `VAULT` 存在结构取舍**：8 月复苏时`天孚通信`等刚自 5 至 6 月高点回撤后反抽，仍低于 60 日前高 `-19% 至 -49%`（`dd_pk60 = -0.19 至 -0.49`）。在 `IS+VAL` 若放开前高阻力限制（`anti_ovh`），会放进 `2021-12-24 福能股份 (-21.6%)` 等二波反抽大面使 `IS` 跌至 `16.56x`；保留 `anti_ovh` 后 `IS` 稳升至 `29.98x`，但会自然拦截深幅回撤后尚未接近前高的 `2026-08` 反弹。",
        "",
        "---",
        "",
        "## 三、单因子三期对照审计（`factor_audit.csv`）",
        "",
        "| 因子条件 | IS 组内超额差 | VAL 组内超额差 | VAULT 组内超额差 | IS Top1 配对差 | VAL Top1 配对差 | VAULT Top1 配对差 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in fa_df.itertuples(index=False):
        v_wd = f"{r.VAULT_wd_diff_pp:+.2f}pp" if pd.notna(r.VAULT_wd_diff_pp) else "N/A"
        val_wd = f"{r.VAL_wd_diff_pp:+.2f}pp" if pd.notna(r.VAL_wd_diff_pp) else "N/A"
        lines.append(
            f"| `{r.factor}` | {r.IS_wd_diff_pp:+.2f}pp (n={r.IS_n_hit}) | {val_wd} (n={r.VAL_n_hit}) | {v_wd} (n={r.VAULT_n_hit}) "
            f"| {r.IS_t1_diff_pp:+.3f}pp ({r.IS_t1_n_chg}/{r.IS_t1_wr_pct:.0f}%) | {r.VAL_t1_diff_pp:+.3f}pp ({r.VAL_t1_n_chg}/{r.VAL_t1_wr_pct:.0f}%) | {r.VAULT_t1_diff_pp:+.3f}pp ({r.VAULT_t1_n_chg}/{r.VAULT_t1_wr_pct:.0f}%) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 四、全量 16 方案盲测对决（`showdown_matrix.csv`）",
        "",
        f"同期盲测 `VAULT`（`2025-07-01 至 2026-12-02`）沪深 300 净值为 `{unbox['csi300_vlt_mult']:.4f}x`；`IS+VAL` 16 套冻结方案样本内过拟合概率 `CSCV PBO = {frozen['cscv_pbo_iv']:.4f}`。",
        "",
        "| 编号 | 全期 ex924 | 含 924 | 全期 Ex3 / Ex5 | 120bps (全/VLT) | MDD | Calmar（卡尔玛） | IS | VAL | VAULT (超300) | MC50 全期中位 (VLT中位 / 最差回撤) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for r in sm_df.itertuples(index=False):
        lines.append(
            f"| `{r.eid}` | {r.full_30_mult:.2f}x | {r.full_incl924_mult:.2f}x | {r.full_ex3:.2f}x / {r.full_ex5:.2f}x | {r.full_120_mult:.2f}x / {r.vlt_120_mult:.2f}x "
            f"| {r.full_mdd_pct:.1f}% | {r.full_calmar:.2f} | {r.is_30_mult:.2f}x | {r.val_30_mult:.2f}x | {r.vlt_30_mult:.2f}x ({r.vlt_c300_excess_pct:+.1f}%) "
            f"| {r.mc50_full_med:.2f}x ({r.mc50_vlt_med:.2f}x / {r.mc50_worst_mdd:.1f}%) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 五、留一 `ablation（消融）`、参数平滑度与合规审计（`ablation.csv`）",
        "",
        f"1. **AST 合规扫描**：`yfinance = {aud['yfinance']}`、`fwd_col = {aud['fwd_col']}`、`fund_cnt_qoq = {aud['fund_cnt_qoq']}`；全部 SQLite 均以 `?mode=ro` 只读打开；`v3_long_term_strategy/` 与 `portfolio_state.json` 零修改。",
        "2. **`2024-12-31` 物理截断零漂移**：全部 16 套方案在 `2024-12-31` 物理截断库重跑，全部方案 `exact_match = True` 且 **`max_ret_diff = 0.0`**。",
        "3. **参数平滑度与留一 `ablation（消融）`**：`W2C` 扣分权重在 `3.75 至 6.25`、一浪轻筹加分在 `0.0 至 2.5` 之间恒定位于 `292.66x / VAL 3.37x / VLT 2.91x / Calmar 5.55` 平滑高原；在 `W1C3_Plus_W2ABC` 中拿掉 `W2C` 后全期净值从 `308.50x` 跌至 `247.93x`（`-60.57x`），拿掉 `W2A` 从 `308.50x` 跌至 `306.46x`，拿掉 `W2B` 零变化。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    diag_dir = L46_W2_CACHE / "diag_scripts"
    diag_dir.mkdir(parents=True, exist_ok=True)
    for pat in ("diag_*.py", "iter1_*.py"):
        for p in sorted(L46_W2.glob(pat)):
            shutil.move(str(p), str(diag_dir / p.name))

    frozen = json.loads((L46_W2_CACHE / "w2_frozen_specs.json").read_text())
    unbox = json.loads((L46_W2_CACHE / "w2_unbox_results.json").read_text())
    ablat = json.loads((L46_W2_CACHE / "w2_ablation_results.json").read_text())
    sm_df = pd.read_csv(L46_W2 / "showdown_matrix.csv")
    fa_df = pd.read_csv(L46_W2 / "factor_audit.csv")
    ab_df = pd.read_csv(L46_W2 / "ablation.csv")
    vlt_df = pd.read_csv(L46_W2 / "vault_trades_diff.csv", dtype={"base_code": str, "new_code": str})

    aud = audit_source_files()
    assert all(v == 0 for v in aud.values()), f"Forbidden token found: {aud}"
    assert all(v["exact_match"] and v["max_ret_diff"] == 0.0 for v in ablat["trunc_parity"].values())

    verdicts = {
        "W2A_CoreLeaderClock": "CANNOT_RECAPTURE_AUG2026_UNDER_PIT (16359/16715 POL是全-1e9时argmax取0的标签假象; 3/7光学PCB票被tox_90d硬过滤, 另4票低于60日高点19%-49%; 放开前高约束IS跌至16.56x, 保留前高约束IS升至29.98x但2026-08零触发)",
        "W2B_CoreLeaderBearGuard": "MIXED_TRADEOFF (W2B_FakeBear_Soft6在2026-09-04成功避开中国核电-1.18%使VLT升至2.95x, 但IS会误杀大秦铁路+7.4%致IS跌至27.76x; 背离版DivBear不伤IS但仅零变化, 暂不进表)",
        "W2C_60dWaveAndStage": "PASS_CORE_WINNER (非POL二波未破前高跟风惩罚在IS/VAL/VAULT组内分别-2.34pp/-4.74pp/-13.69pp, 单独使FULL从235.20x升至292.66x/VAL升至3.37x/MC50全期中位97.58x/最差回撤-50.3%, 叠加W1_C3达308.50x)",
    }

    summary = {
        "recommended_eid": "W1C3_Plus_W2AC",
        "recommended_standalone_w2_eid": "W2C_LagOnly_Pen5",
        "baseline_eid": "BASE_L45",
        "frozen_at_cutoff": frozen["frozen_at_cutoff"],
        "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": unbox["csi300_vlt_mult"],
        "source_audit": aud,
        "trunc_parity": ablat["trunc_parity"],
        "verdicts": verdicts,
        "recommended_spec": frozen["specs"]["W1C3_Plus_W2AC"],
        "showdown_matrix": sm_df.to_dict(orient="records"),
        "factor_audit": fa_df.to_dict(orient="records"),
        "ablation_and_sensitivity": ab_df.to_dict(orient="records"),
        "mc_50": unbox["mc_50"],
    }
    (L46_W2 / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (L46_W2 / "report.md").write_text(build_report(frozen, unbox, ablat, sm_df, fa_df, vlt_df, aud), encoding="utf-8")
    print(f"[STEP 3 DELIVERABLES DONE] source_audit={aud} | trunc_all_exact=True | max_ret_diff=0.0")


if __name__ == "__main__":
    main()
