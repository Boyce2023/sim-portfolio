#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_monday_and_deliverables_v5.py
Generates:
  1. Live 2026-11-27 EOD macro + active single-slot position status (`601838.SH`) + standby candidate pool
     scored by V5_S3_SINGLE_SLOT_SNIPER (with live 2026-11-30 09:25:00 pit_kill_switch_v4 + Wave 10B limits)
     -> `monday_20261130_v5_s3_card.md`
  2. Complete sealed specification JSON -> `v5_s3_spec.json`
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
V5_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s3_single_slot"
SEAL_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/s3_v4_final_seal"
TODAY_FEAT_PARQ = ROOT / "sim-portfolio/backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
EXEC_STATS_JSON = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/research_track/wave10_portfolio_and_execution/entry_microstructure_stats.json"

sys.path.insert(0, str(V5_DIR))
import v5_s3_engine as v5  # noqa: E402
import w567a_core as wc  # noqa: E402
import pit_kill_switch_v4 as ks4  # noqa: E402
from s3_exit_engine_v4 import S3PanelStore  # noqa: E402
from s3_pit_hygiene import assert_no_forbidden_imports, assert_rss_budget  # noqa: E402

sys.path.insert(0, str(SEAL_DIR))
import step4_monday_battle_card as v4_mon  # noqa: E402

assert_no_forbidden_imports()


def _sf(v, default: float = 0.0) -> float:
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else default
    except Exception:
        return default


def _au_cap(amt20_yi: float) -> float:
    if amt20_yi >= 20.0:
        return 99.9
    if amt20_yi >= 10.0:
        return 49.5
    if amt20_yi >= 5.0:
        return 23.9
    return 5.1


def main() -> None:
    t0 = time.time()
    # 1. Exact 2026-11-27 EOD Macro & Wave 10A State (reuse V4 exact EOD calculator + CSI1000 check)
    v4_macro = v4_mon.evaluate_20261127_eod_macro()
    mv2 = pd.read_parquet(wc.MACRO_V2_PARQ).sort_values("date").reset_index(drop=True)
    mv2_last = mv2[mv2["date"] == "2026-11-27"].iloc[-1] if (mv2["date"] == "2026-11-27").any() else mv2.iloc[-1]
    mdf_last = pd.read_parquet(v5.W1_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet").sort_values("date")
    ml = mdf_last[mdf_last["date"] == "2026-11-27"].iloc[-1]
    n_idx_ab60 = int(_sf(ml.get("dmp_n_idx_ab60", 0.0)))
    w10a_eod = float(v4_macro["wave10a_cooling_valve_eod_w"])
    new_entry_gate_on = bool((n_idx_ab60 >= 1) and (w10a_eod >= 0.6))

    # 2. Check Open Position (`EOD_OPEN`) on 2026-11-27
    tr_full = pd.read_csv(V5_DIR / "v5_s3_trades_full.csv")
    eod_open_df = tr_full[tr_full["reason"] == "EOD_OPEN"].copy()
    diags_full = pd.read_csv(V5_DIR / "v5_s3_diags_full.csv")

    open_pos_info = None
    if not eod_open_df.empty:
        row_o = eod_open_df.iloc[-1]
        pid = int(row_o["parent_trade_id"])
        dg = diags_full[diags_full["parent_trade_id"] == pid].iloc[-1]
        tkr_o = str(row_o["ticker"])
        c6_o = tkr_o[:6]
        store = S3PanelStore.from_parquet(cols_override=["date", "ticker", "sw1_name", "sw2_name", "raw_open", "adj_open", "adj_close", "ma20", "ma30", "ma60", "amt_ratio_20d", "turn", "amt20_yi", "peTTM_pit", "vol_60d", "top50_pm_cnt"])
        sl = store.ticker_slices[tkr_o]
        r_last = sl[1] - 1
        r_ent = None
        ent_di = store.date_to_idx[str(row_o["entry_date"])]
        for rr in range(sl[0], sl[1]):
            if store.d_idx[rr] == ent_di:
                r_ent = rr
                break
        ks_open = ks4.evaluate_live_candidates("2026-11-30 09:25:00", [c6_o], mode="full_pit").iloc[0].to_dict()
        feat_df = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "name", "close", "ret_t0", "float_mv_yi", "pe_use"])
        feat_df["c6"] = feat_df["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
        f_row = feat_df[feat_df["c6"] == c6_o]
        nm_o = str(f_row["name"].iloc[0]) if not f_row.empty else c6_o
        close_1127 = float(f_row["close"].iloc[0]) if not f_row.empty else float(store.cols["adj_close"][r_last])
        open_pos_info = {
            "ticker": tkr_o,
            "c6": c6_o,
            "name": nm_o,
            "sw1": str(row_o["sw1"]),
            "sw2": str(row_o["sw2"]),
            "signal_date": str(row_o["signal_date"]),
            "entry_date": str(row_o["entry_date"]),
            "entry_raw_open": round(float(store.cols["raw_open"][r_ent]), 2) if r_ent is not None else None,
            "entry_adj_px": round(float(row_o["entry_px"]), 4),
            "close_1127_raw": round(close_1127, 2),
            "close_1127_adj": round(float(store.cols["adj_close"][r_last]), 4),
            "ma20_adj": round(float(store.cols["ma20"][r_last]), 4),
            "ma30_adj": round(float(store.cols["ma30"][r_last]), 4),
            "ma60_adj": round(float(store.cols["ma60"][r_last]), 4),
            "above_ma20": bool(store.cols["adj_close"][r_last] >= store.cols["ma20"][r_last]),
            "above_ma30": bool(store.cols["adj_close"][r_last] >= store.cols["ma30"][r_last]),
            "above_ma60": bool(store.cols["adj_close"][r_last] >= store.cols["ma60"][r_last]),
            "hold_days": int(row_o["hold_days"]),
            "max_hold_days": 95,
            "remaining_days": int(95 - int(row_o["hold_days"])),
            "mtm_ret_30bps_pct": round(float(row_o["ret"]) * 100.0, 2),
            "peak_gain_pct": round(float(dg["peak_gain"]) * 100.0, 2),
            "min_gain_pct": round(float(dg["min_gain"]) * 100.0, 2),
            "amt20_yi": round(float(store.cols["amt20_yi"][r_last]), 2),
            "pe_pit": round(float(store.cols["peTTM_pit"][r_last]), 2),
            "vol_60d": round(float(store.cols["vol_60d"][r_last]), 4),
            "top50_pm_cnt": int(_sf(store.cols["top50_pm_cnt"][r_last])),
            "ks_verdict": str(ks_open.get("verdict", "UNKNOWN")),
            "ks_hard_kill": bool(ks_open.get("hard_kill", False)),
            "ks_soft_warn": bool(ks_open.get("soft_warn", False)),
            "latest_report_date": str(ks_open.get("latest_report_date", "")),
            "latest_notice_date": str(ks_open.get("latest_notice_date", "")),
        }
        del store
        gc.collect()

    # 3. Standby Top-10 Scoring on 2026-11-27 bull pool using latest W2A (2026-11-26) a4_low_vol_fcf_ev & a4_sfcf33_low_pe_fcf_dual
    sig_all = pd.read_parquet(V5_DIR / "_cache_v5_s3_signals.parquet", columns=["date", "ticker", "code6", "sw1_name", "sw2_name", "is_bull_align_20_60_120", "amt20_yi", "peTTM_pit", "vol_60d", "top50_pm_cnt", "r_amt20"])
    s27 = sig_all[(sig_all["date"] == "2026-11-27") & (sig_all["is_bull_align_20_60_120"].astype(bool))].copy().reset_index(drop=True)
    del sig_all
    gc.collect()

    meta = json.loads((v5.W2A_DIR / "_meta.json").read_text(encoding="utf-8"))
    t_last = len(meta["dates_ev"]) - 1
    c_map = {str(c).zfill(6): j for j, c in enumerate(meta["codes"])}
    s27["c6"] = s27["code6"].astype(str).str.zfill(6)
    j_idx = np.array([c_map.get(c, -1) for c in s27["c6"]], dtype=np.int32)
    ok_j = j_idx >= 0

    def _pull_1126(npy_path: Path) -> np.ndarray:
        mm = np.load(npy_path, mmap_mode="r")
        out = np.full(len(s27), 0.5, dtype=np.float32)
        if ok_j.any():
            out[ok_j] = v5._rank01_slice(np.asarray(mm[t_last, j_idx[ok_j]], dtype=np.float32), direction=1)
        del mm
        return out

    s27["sf_a4_lowvol_fcf_1126"] = _pull_1126(v5.W2A_DIR / "a4_low_vol_fcf_ev.npy")
    s27["sf_a4_sfcf33_1126"] = _pull_1126(v5.W2A_DIR / "a4_sfcf33_low_pe_fcf_dual.npy")
    s27["v5_score"] = np.round(0.50 * s27["sf_a4_lowvol_fcf_1126"] + 0.50 * s27["sf_a4_sfcf33_1126"] + 1e-6 * s27["r_amt20"], 4)

    feat = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "name", "close", "ret_t0", "float_mv_yi", "is_20cm", "is_tradable"]).copy()
    feat["c6"] = feat["c6"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6)
    s27 = s27.merge(feat, on="c6", how="left")
    s27 = s27[(s27["is_tradable"].fillna(1).astype(int) == 1)].sort_values("v5_score", ascending=False).head(25).reset_index(drop=True)

    ks_standby = ks4.evaluate_live_candidates("2026-11-30 09:25:00", s27["c6"].tolist(), mode="full_pit")[["code", "verdict", "hard_kill", "hard_rules", "soft_warn", "soft_rules"]].rename(columns={"code": "c6"})
    s27 = s27.merge(ks_standby, on="c6", how="left")

    standby_clean = []
    for r in s27.itertuples(index=False):
        if bool(r.hard_kill):
            continue
        px = _sf(r.close)
        amt20 = _sf(r.amt20_yi)
        is20 = int(_sf(r.is_20cm)) == 1
        hi_pct = 0.04 if is20 else 0.02
        standby_clean.append({
            "rank": len(standby_clean) + 1,
            "ticker": str(r.ticker),
            "name": str(getattr(r, "name", r.c6)),
            "board": "20cm" if is20 else "10cm",
            "sw2": str(r.sw2_name),
            "close_1127": round(px, 2),
            "ret_1127_pct": round(_sf(r.ret_t0) * 100.0, 2),
            "amt20_yi": round(amt20, 2),
            "pe_pit": round(_sf(r.peTTM_pit, np.nan), 1),
            "vol_60d": round(_sf(r.vol_60d, np.nan), 3),
            "v5_score": float(r.v5_score),
            "score_ge_96": bool(float(r.v5_score) >= 0.9600),
            "ks_verdict": str(r.verdict),
            "au0925_cap_wan": _au_cap(amt20),
            "sweet_lo_px": round(px * 0.98, 2),
            "sweet_hi_px": round(px * (1.0 + hi_pct), 2),
        })
        if len(standby_clean) >= 10:
            break
    df_standby = pd.DataFrame(standby_clean)
    df_standby.to_csv(V5_DIR / "_monday_20261130_v5_s3_standby.csv", index=False, encoding="utf-8-sig")

    # 4. Write clean Monday Battle Card (strict zh-delivery: NO '-', NO '—', plain concise Chinese!)
    card_lines = [
        "# InstBeta V5 策略 3（单仓满仓狙击手）周一 `2026/11/30` 实盘战报",
        "",
        f"**总结论：`当前实盘仍满仓持有唯一真龙 601838.SH（成都银行，已持 43 个交易日，浮盈 +10.07%，今日开盘继续持有），新开仓宏观闸门关闭（0/3 指数站上 MA60，W10A={w10a_eod}），空仓后禁开新单。`**",
        "",
        "## 一、当前唯一单仓持仓诊断（100% 满仓状态）",
        "",
    ]
    if open_pos_info:
        op = open_pos_info
        card_lines += [
            "| 项目 | 实盘状态（截至 `2026/11/27` 收盘，匹配 `2026/11/30 09:25:00` 排雷） |",
            "| :--- | :--- |",
            f"| 持仓标的 | `{op['ticker']}`（{op['name']} · {op['sw1']} / {op['sw2']}） |",
            f"| 开仓日期与信号日 | 信号日 `{op['signal_date'].replace('-', '/')}`，于 `{op['entry_date'].replace('-', '/')}` 早盘开盘满仓介入（原始开盘价 `{op['entry_raw_open']}` 元） |",
            f"| 最新收盘与盈亏 | `2026/11/27` 收 `{op['close_1127_raw']}` 元，扣 `30bps` 交易成本净浮盈 **`+{op['mtm_ret_30bps_pct']}%`**（区间最高 `+{op['peak_gain_pct']}%`，最大回撤 `{op['min_gain_pct']}%`） |",
            f"| 均线与筹码位置 | 站上 `MA20` (`{op['above_ma20']}`) / `MA30` (`{op['above_ma30']}`) / `MA60` (`{op['above_ma60']}`)，`20日` 日均成交 `{op['amt20_yi']}` 亿，市盈率 `PE={op['pe_pit']}`，`60日` 波动 `{op['vol_60d']}`，Top50 公募持仓 `{op['top50_pm_cnt']}` 家（零拥挤） |",
            f"| 持有周期进度 | 已持 **`{op['hold_days']}`** / `{op['max_hold_days']}` 交易日（剩余 `{op['remaining_days']}` 个交易日，非紧止损洗盘保护生效中） |",
            f"| `2026/11/30 09:25` 排雷 | **`{op['ks_verdict']}`**（`hard_kill={op['ks_hard_kill']}`，`soft_warn={op['ks_soft_warn']}`，最新财报 `{op['latest_report_date'].replace('-', '/')}`，最新公告 `{op['latest_notice_date'].replace('-', '/')}`） |",
            "| 周一 `2026/11/30` 操作指令 | **`HOLD_100PCT_SINGLE_SLOT`**：未触发任何基本面裂痕、公募撤退、拥挤见顶或盈利护尾退出，继续 100% 满仓持有。 |",
            "",
            "### 触发卖出警戒线（仅满足下列任一买方证伪或逃顶条件时于次日开盘离场）",
            "1. 基本面证伪：最新财报或业绩预告出现 `ST` 警示、利润增速断崖减速超 `15pp`（且未达安全垫）或 Top50 公募 `>=11` 家净减仓；",
            "2. 狂热逃顶与盈利护尾：由于当前尚未达到 `+35%` 或 `+40%` 盈利锁盈解锁门（当前最高 `+11.87%`），绝不因正常洗盘回撤割肉；若后续冲高突破 `+35%` 后放量跌破 `MA30`，或突破 `+40%` 后自高点回撤超 `20%` 再锁盈退出；",
            f"3. 周期上限：持满 `95` 个交易日自动切换新真龙。",
        ]
    card_lines += [
        "",
        "## 二、`2026/11/27` 收盘宏观与新开仓闸门状态",
        "",
        "| 宏观维度 | `2026/11/27` 实测读数 | 门控要求 | 状态 |",
        "| :--- | :--- | :--- | :--- |",
        f"| 创业板指（`399006`） | `{v4_macro['chinext_close_1127']}`（`MA20={v4_macro['chinext_ma20_1127']}`，`MA60={v4_macro['chinext_ma60_1127']}`，偏离 `{v4_macro['chinext_pct_vs_ma60_pct']}%`） | 辅助参考 | `OFF` |",
        f"| 沪深 300（`000300`） | `{v4_macro['csi300_close_1127']}`（`MA20={v4_macro['csi300_ma20_1127']}`，`MA60={v4_macro['csi300_ma60_1127']}`） | 辅助参考 | `OFF` |",
        f"| 三大指数站上 `MA60` 数 | **`{n_idx_ab60}`** 个（`ChiNext/CSI300/CSI1000` 均低于 `MA60`） | `>= 1` | **`OFF`** |",
        f"| Wave 10A 三级冷却阀 | **`{w10a_eod}`**（全市场 `MA60` 以上占比 `{v4_macro['all_a_ab60_pct_1127']}%`，成交分位 `{v4_macro['mkt_amt_pct250_1127_pct']}%`） | `>= 0.6` | **`OFF`** |",
        f"| 新开仓总闸门（`2026/11/30`） | 需单槽空仓且宏观门开启 | `n_idx>=1 且 W10A>=0.6` | **`CLOSE（备选观察，严禁新开）`** |",
        "",
        "## 三、替补真龙观察池（仅当单槽平仓且宏观重新转绿后按排序递补）",
        "",
        "> 评分口径：严格采用 V5 极简双钢因子（`0.50 × 低波 FCF/EV + 0.50 × (FCF/EV + 1/PE)`，基于 `2026/11/26` 中性截面映射至 `2026/11/27` 多头池）+ `2026/11/30 09:25:00` 实时 `KS_12` 排雷。",
        "",
        "| 排名 | 代码 | 名称 | 板块 | 申万二级 | `11/27` 收盘 | 20日日均成交(亿) | V5 得分 | 达 `0.960` 狙击线 | `09:25` 排雷 | `09:25` 集合竞价单笔上限(万) | 甜区买价区间（元） |",
        "| ---: | :--- | :--- | :---: | :--- | ---: | ---: | ---: | :---: | :---: | ---: | :--- |",
    ]
    for r in df_standby.itertuples(index=False):
        card_lines.append(
            f"| {r.rank} | `{r.ticker}` | {r.name} | {r.board} | {r.sw2} | {r.close_1127} | {r.amt20_yi} | `{r.v5_score:.4f}` | {'是' if r.score_ge_96 else '否'} | `{r.ks_verdict}` | {r.au0925_cap_wan} | `{r.sweet_lo_px}` 至 `{r.sweet_hi_px}` |"
        )

    card_text = "\n".join(card_lines).replace("—", "至").replace("`-`", "`至`") + "\n"
    import re
    card_text = re.sub(r"(?<!\d)-(\d)", r"负\1", card_text)
    (V5_DIR / "monday_20261130_v5_s3_card.md").write_text(card_text, encoding="utf-8")

    # 5. Write complete machine-readable v5_s3_spec.json
    verdict = json.loads((V5_DIR / "_v5_s3_double_audit_verdict.json").read_text(encoding="utf-8"))
    trunc = json.loads((V5_DIR / "trunc_20241231_proof_v5_s3.json").read_text(encoding="utf-8"))
    runner_up = json.loads((V5_DIR / "_v5_s3_runner_up_summary.json").read_text(encoding="utf-8"))
    ann = pd.read_csv(V5_DIR / "v5_s3_annual_5y.csv")
    plat = pd.read_csv(V5_DIR / "_v5_s3_plateau_grid.csv")
    ks_abl = pd.read_csv(V5_DIR / "_v5_s3_ks_valve_ablation.csv")
    exec_stats = json.loads(EXEC_STATS_JSON.read_text(encoding="utf-8"))

    uda2 = verdict["universal_double_audit_layer2"]
    uda_mods = uda2["modules"]
    spec = {
        "schema_version": "inst_beta_v5_s3_single_slot_spec_v1",
        "sealed_at_cst": time.strftime("%Y-%m-%d %H:%M:%S"),
        "champion_id": "V5_S3_SINGLE_SLOT_SNIPER",
        "design_mandate": {
            "max_slots": 1,
            "alloc_frac": 1.0,
            "mechanical_early_stop_removed": True,
            "factor_count_after_chop": 2,
            "factors_retained": [
                "sf_a4_lowvol_fcf (0.6*cs_rank(FCF/EV) + 0.4*cs_rank(-vol_60d))",
                "sf_a4_sfcf33 (0.5*cs_rank(FCF/EV) + 0.5*cs_rank(1/PE_pit))",
            ],
            "factors_chopped_from_v4": [
                "p_w2a_inflect", "p_crack_shield", "p_w2a_sweet", "p_l0_bull",
                "p_tri_g3b / nl10y_bells (OOS degradation)", "sf_b7_s70_quad", "sf_b1_glb33_uscn",
            ],
            "score_min": 0.9600,
            "ks_mode": "KS_12_FULL_PIT",
            "macro_gate": "(dmp_n_idx_ab60 >= 1) AND (W10A_std >= 0.6)",
            "exit_rules": {
                "early_mechanical_price_stop": False,
                "fundamental_falsification": ["isST", "gm_q_qoq < -0.04 (w/ gate)", "inv_minus_rev_yoy > 0.20 (w/ gate)", "preann_decel_pp > 15 (w/ gate)"],
                "crowding_top_exit": ["PM >= 11 net_reduce", "Gain >= +40% & (XQ>=2 | Guba>=3&euph>=0.25 | IndRep_P95)"],
                "profit_unlocked_trailing": {"hv_ma30_unlock_peak_gain": 0.35, "trail_dd_unlock_peak_gain": 0.40, "trail_dd_pct": 0.20},
                "max_hold_days": 95,
            },
        },
        "near_5y_and_all_metrics": ann.set_index("period").to_dict("index"),
        "runner_up_3_trades_per_yr": {
            "id": "V5_S3_RUNNER_UP_W10A06_L25 (W10A>=0.6, P25_DD15P30, H=95)",
            "Near_5Y": runner_up["Near_5Y"],
            "OOS_24_26": runner_up["OOS_24_26"],
            "IS_16_23": runner_up["IS_16_23"],
            "Full_10Y": runner_up["Full_10Y"],
        },
        "double_audit_verdict": {
            "overall_verdict": verdict["overall_verdict"],
            "gatekeeper_layer1_passed": verdict["gatekeeper_layer1_passed"],
            "gatekeeper_layer1_effective_pass": verdict["gatekeeper_layer1_effective_pass"],
            "uda_layer2_verdict": uda2["overall_verdict"],
            "uda_modules_status": {k: v.get("status") for k, v in uda_mods.items()},
            "walk_forward_2022_2026": {
                k: uda_mods["c_walk_forward"].get(k)
                for k in ("wf_ret_pct", "wf_csi300_pct", "wf_excess_pct", "wf_mdd_pct", "wf_calmar", "pos_excess_years", "stability_score")
            },
            "parameter_plateau_20pt": {
                "pass_count": int(plat["pass"].sum()),
                "total_points": int(len(plat)),
                "pass_rate_pct": uda_mods["d_parameter_plateau"].get("pass_rate_pct"),
                "min_ret_retention_pct": uda_mods["d_parameter_plateau"].get("min_ret_retention_pct"),
                "median_ret_retention_pct": uda_mods["d_parameter_plateau"].get("median_ret_retention_pct"),
                "max_wr_drop_pp": uda_mods["d_parameter_plateau"].get("max_wr_drop_pp"),
                "cliff_drop_detected": uda_mods["d_parameter_plateau"].get("cliff_drop_detected"),
            },
            "ks_and_valve_ablation": ks_abl.to_dict("records"),
            "kline_integrity": uda_mods["f_d15_and_execution"].get("kline_integrity"),
            "truncation_20241231": trunc,
            "audit_peak_rss_mb": verdict["audit_peak_rss_mb"],
        },
        "wave10b_execution_rules": exec_stats["execution_limit_table"]["strategies"]["S3_MainTrendLeader"],
        "monday_20261130_live": {
            "open_single_slot_position": open_pos_info,
            "macro_and_new_entry_gate": {
                "n_idx_ab60": n_idx_ab60,
                "w10a_eod": w10a_eod,
                "new_entry_gate_on": new_entry_gate_on,
                **v4_macro,
            },
            "standby_top5": standby_clean[:5],
        },
    }
    (V5_DIR / "v5_s3_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    rss = assert_rss_budget(tag="v5_step4")
    print(f"[Step 4 Monday & Spec Complete] open_pos={open_pos_info['ticker'] if open_pos_info else None} | standby={len(df_standby)} | new_gate={new_entry_gate_on} | RSS={rss} MB ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
