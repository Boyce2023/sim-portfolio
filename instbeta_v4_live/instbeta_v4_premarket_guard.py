#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
instbeta_v4_premarket_guard.py
InstBeta V4 10-Second Automated Pre-Market Risk Guard & Auction Split Order Card Generator.

Integrates:
  - shared_audit_engine/pit_kill_switch_v4.py (12 HARD_KILL rules + live cninfo ?mode=ro + xueqiu ?mode=ro)
  - Wave 10B open-gap sweet spots & abort lines (10cm / 20cm / S1 Mode C pullback, zero Mode B close)
  - Wave 10B 09:25 auction single-order cap by amt20 (7.2w / 20.6w / 46.4w / 151.3w) + 09:30-09:45 split guidance
  - Wave 10A 3-tier cooling valve & 5-state regime + S1 W1 weekly macro shield

ZERO auto-execution, ZERO V22.0 touch, ZERO akshare/yfinance, SQLite ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ISOLATION_GUARD = "INSTBETA_V4_ONLY_NO_V22"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
LIVE_DIR = Path(__file__).resolve().parent
SHARED_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/shared_audit_engine"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

import pit_kill_switch_v4 as ks4  # noqa: E402

DATA_DIR = SIM / "data"
AUCTION_DB = DATA_DIR / "auction/auction.db"
WEEKLY_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/wave2_factors/master_weekly_1000factors_pit.parquet"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
S2_REG_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/a2_w1b_regime_and_defense/s2_4state_regime_2016_2026_pit.parquet"
TODAY_FEAT_PARQ = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"

FORBIDDEN_V22_PATTERNS = (
    "real_broker_trades_cn.json",
    "portfolio_state.json",
    "strategy_astock.md",
    "sim-portfolio/scripts/",
)


def assert_isolated_path(path: str | Path, write: bool = False) -> Path:
    p = Path(path).resolve()
    s = str(p)
    for pat in FORBIDDEN_V22_PATTERNS:
        assert pat not in s, f"ISOLATION VIOLATION: {s}"
    if write:
        assert str(p).startswith(str(LIVE_DIR.resolve())) or str(p).startswith("/tmp/") or str(p).startswith("/private/tmp/"), (
            f"ISOLATION VIOLATION: write outside instbeta_v4_live or /tmp forbidden: {s}"
        )
    return p


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def is_20cm_board(code6: str) -> bool:
    return str(code6).zfill(6).startswith(("300", "301", "302", "688", "689"))


def auction_0925_cap_wan(amt20_yi: float) -> tuple[float, str]:
    """Wave 10B 09:25 single-order cap (in 10k RMB) based on amt20 liquidity tier."""
    if not np.isfinite(amt20_yi) or amt20_yi < 2.0:
        return 0.0, "BELOW_2YI_EXCLUDED"
    if amt20_yi < 5.0:
        return 7.2, "2至5亿"
    if amt20_yi < 10.0:
        return 20.6, "5至10亿"
    if amt20_yi < 20.0:
        return 46.4, "10至20亿"
    return 151.3, "20亿以上"


def compute_open_band(strategy_id: str, code6: str, prev_close: float) -> dict[str, Any]:
    """
    Wave 10B open-gap sweet band, Mode C pullback dip limit, and hard abort threshold.
    Mode B (14:50 close) is strictly DISABLED across all tracks.
    """
    sid = str(strategy_id).upper()
    is_20 = is_20cm_board(code6)
    if sid.startswith("S1"):
        lo_pct, hi_pct, abort_pct, mode_c_pct = -2.5, 4.0, 5.0, 2.0
        band_label = "S1专属[负2.5%,+4.0%]"
        gap_rule = "开盘[负2.5%,+4.0%]直买；+4.0%至+5.0%转Mode C等T+1至T+3回踩前收+2.0%限价挂单；>+5.0%坚决放弃；严禁Mode B尾盘买"
    elif is_20:
        lo_pct, hi_pct, abort_pct, mode_c_pct = -2.0, 4.0, 4.0, 1.5
        band_label = "20cm[负2.0%,+4.0%]"
        gap_rule = "开盘[负2.0%,+4.0%]甜区直买；>+4.0%若高开可转Mode C回踩前收+1.5%接回(超+5.0%放弃)；严禁Mode B尾盘买"
    else:
        lo_pct, hi_pct, abort_pct, mode_c_pct = -2.0, 2.0, 2.0, None
        band_label = "10cm主板[负2.0%,+2.0%]"
        gap_rule = "开盘[负2.0%,+2.0%]甜区直买；>+2.0%直接放弃不追高；严禁Mode B尾盘买"

    has_px = np.isfinite(prev_close) and prev_close > 0
    return {
        "board_type": "20cm_CYB_STAR" if is_20 else "10cm_MAIN",
        "sweet_lo_pct": lo_pct,
        "sweet_hi_pct": hi_pct,
        "hard_abort_pct": abort_pct,
        "mode_c_dip_pct": mode_c_pct,
        "mode_b_allowed": False,
        "band_label": band_label,
        "sweet_lo_px": round(prev_close * (1.0 + lo_pct / 100.0), 2) if has_px else None,
        "sweet_hi_px": round(prev_close * (1.0 + hi_pct / 100.0), 2) if has_px else None,
        "hard_abort_px": round(prev_close * (1.0 + abort_pct / 100.0), 2) if has_px else None,
        "mode_c_dip_px": round(prev_close * (1.0 + mode_c_pct / 100.0), 2) if (has_px and mode_c_pct is not None) else None,
        "gap_rule": gap_rule,
    }


def evaluate_macro_lights(as_of_date: str | None = None) -> dict[str, Any]:
    """Read-only evaluation of S1 W1 weekly waterpool shield + Wave 10A 3-tier cooling valve + 5-state regime."""
    cut = as_of_date or "2099-12-31"
    wk = pd.read_parquet(WEEKLY_PARQ, columns=[
        "date", "entry_date", "gate_g2_drain_welded", "wp_net_waterpool_trading_mcap_3m",
        "wp_inject_total_incl_div_mcap_12m", "wp_net_waterpool_incl_div_mcap_12m", "f5_me_exchange_surv_w30",
    ])
    wk = wk[wk["entry_date"].notna()].copy()
    wk["ed"] = wk["entry_date"].astype(str).str.slice(0, 10)
    wk = wk[wk["ed"] <= cut].sort_values("ed")
    wk_last = wk.iloc[-1]
    inj = float(wk_last["wp_inject_total_incl_div_mcap_12m"])
    nwp = float(wk_last["wp_net_waterpool_incl_div_mcap_12m"])
    srv = float(wk_last["f5_me_exchange_surv_w30"])
    w1_red = bool((inj < 1.95) and (nwp < 0.0))
    w2_red = bool((nwp < 0.0) and (srv >= 2.0))

    pb = pd.read_parquet(PB_PARQ, columns=[
        "date", "pct_above_ma60", "mkt_amt_pct250", "mkt_amt_ratio20", "mkt_amt_jump_1d",
        "up_ratio", "csi300_close", "csi300_ma60", "csi300_cc_ret", "ew_lvl", "ew_dd60", "v3_score_eod",
    ])
    w1b = pd.read_parquet(W1B_PARQ, columns=[
        "date", "llm_is_hard_action_rescue_1d", "llm_is_strong_rescue_5d",
        "pos_cluster_causal_10d", "w1b_bench_dd60_min5d", "w1b_v3_max5_eod_or_live",
    ])
    pb = pb[pb["date"] <= cut].sort_values("date")
    w1b = w1b[w1b["date"] <= cut].sort_values("date")
    m = pb.merge(w1b, on="date", how="inner").tail(120).reset_index(drop=True)
    last = m.iloc[-1]
    r5 = float(m["csi300_close"].iloc[-1] / m["csi300_close"].iloc[-6] - 1.0) if len(m) >= 6 else 0.0
    l1 = float(last["llm_is_hard_action_rescue_1d"] or 0.0)
    l5 = float(last["llm_is_strong_rescue_5d"] or 0.0)
    v3e = float(last["v3_score_eod"] or 0.0)
    amt250 = float(last["mkt_amt_pct250"] or 0.5)
    c3r1 = float(last["csi300_cc_ret"] or 0.0)
    ma60 = float(last["pct_above_ma60"] or 0.5)
    ovr_trig = bool(((l1 >= 1 or l5 >= 1) and (v3e >= 65 or amt250 >= 0.50 or c3r1 >= 0.02)) or (v3e >= 70 and c3r1 >= 0.015))
    fast_cap = 1.0 if ((amt250 >= 0.50 and (ma60 >= 0.25 or r5 > 0.015)) or ma60 >= 0.35) else 0.5

    return {
        "signal_eod_date": str(last["date"]),
        "weekly_entry_date": str(wk_last["ed"]),
        "s1_w1_shield_red": w1_red,
        "s1_w2_shield_red": w2_red,
        "wp_inject_12m_pct": round(inj, 4),
        "wp_net_waterpool_12m": round(nwp, 4),
        "exchange_surv_w30": srv,
        "s1_macro_verdict": "SKIP_0PCT_WEEKLY_SHIELD_RED" if w1_red else ("ACTIVE_FAST_REENTRY_50PCT" if ovr_trig else "ACTIVE_100PCT"),
        "wave10a_fast_reentry_override": ovr_trig,
        "global_valve_weight": fast_cap if ovr_trig else (0.0 if ma60 < 0.25 and amt250 < 0.25 else 1.0),
        "csi300_cc_ret_pct": round(c3r1 * 100.0, 2),
        "v3_score_eod": round(v3e, 2),
        "pct_above_ma60_pct": round(ma60 * 100.0, 2),
        "mkt_amt_pct250_pct": round(amt250 * 100.0, 1),
    }


def _load_candidates(inputs: list[tuple[str, str | Path]]) -> pd.DataFrame:
    """Load and normalize S1/S2/S3 candidate tables (CSV or JSON) into a single DataFrame."""
    frames = []
    feat_df = None
    for sid_hint, path in inputs:
        p = assert_isolated_path(path, write=False)
        if p.suffix.lower() == ".json":
            raw = json.loads(p.read_text(encoding="utf-8"))
            df = pd.DataFrame(raw if isinstance(raw, list) else raw.get("candidates", raw.get("rows", [])))
        else:
            df = pd.read_csv(p)
        if df.empty:
            continue
        df = df.copy()
        if "strategy_id" not in df.columns:
            df["strategy_id"] = sid_hint
        code_col = "c6" if "c6" in df.columns else ("code" if "code" in df.columns else "ticker")
        df["c6"] = df[code_col].astype(str).map(ks4.norm_code)
        if "name" not in df.columns:
            df["name"] = df["c6"]
        if "amt20_yi" not in df.columns or "close_1127" not in df.columns:
            if feat_df is None and TODAY_FEAT_PARQ.exists():
                feat_df = pd.read_parquet(TODAY_FEAT_PARQ, columns=["c6", "name", "close", "amt20_pre_yi", "amount_yi", "sw1", "sw2"])
                feat_df["c6"] = feat_df["c6"].astype(str).str.zfill(6)
                feat_df["amt20_calc"] = (19.0 * feat_df["amt20_pre_yi"].fillna(0.0) + feat_df["amount_yi"].fillna(0.0)) / 20.0
            if feat_df is not None:
                df = df.merge(feat_df[["c6", "close", "amt20_calc", "sw1", "sw2"]], on="c6", how="left", suffixes=("", "_f"))
                if "amt20_yi" not in df.columns:
                    df["amt20_yi"] = df["amt20_calc"]
        px_col = next((c for c in ("close_1127", "prev_close", "close", "t0_close") if c in df.columns), None)
        df["prev_close"] = pd.to_numeric(df[px_col], errors="coerce") if px_col else np.nan
        df["amt20_yi"] = pd.to_numeric(df.get("amt20_yi", np.nan), errors="coerce")
        if "card_rank" not in df.columns:
            df["card_rank"] = np.arange(1, len(df) + 1)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def generate_premarket_card(
    candidate_inputs: list[tuple[str, str | Path]],
    as_of_dt_cst: str = "2026-11-30 09:25:00",
    slot_budget_wan: float = 20.0,
    shadow_ledger_path: str | Path | None = None,
    out_md: str | Path | None = None,
    out_json: str | Path | None = None,
    macro_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run full pre-open Kill-Switch + Macro Light + Wave 10B auction split order card in <10s."""
    t0 = time.time()
    cands = _load_candidates(candidate_inputs)
    macro = dict(macro_override) if macro_override is not None else evaluate_macro_lights(as_of_dt_cst[:10])

    # Read-only check of current shadow ledger holdings (prevent duplicate / SW2 cap breach)
    held_codes, held_sw2 = set(), set()
    if shadow_ledger_path and Path(shadow_ledger_path).exists():
        p_led = assert_isolated_path(shadow_ledger_path, write=False)
        led = json.loads(p_led.read_text(encoding="utf-8"))
        assert led.get("isolation_guard") == ISOLATION_GUARD
        for pos in led.get("positions", []):
            held_codes.add(str(pos.get("code", "")).zfill(6))
            if pos.get("sw2"):
                held_sw2.add(str(pos["sw2"]))

    ks_map: dict[str, dict[str, Any]] = {}
    if not cands.empty:
        codes = sorted(set(cands["c6"].tolist()))
        ks_df = ks4.evaluate_live_candidates(as_of_dt_cst, codes, mode="full_pit", live_db_refresh=True)
        ks_map = {str(r["code"]).zfill(6): r.to_dict() for _, r in ks_df.iterrows()}

    rows: list[dict[str, Any]] = []
    for _, r in cands.iterrows():
        c6 = str(r["c6"]).zfill(6)
        sid = str(r.get("strategy_id", "S1")).upper()
        kr = ks_map.get(c6, {})
        ks_verd = str(kr.get("verdict", r.get("ks_v4_verdict", "UNKNOWN")))
        hard_rules = str(kr.get("hard_rules", ""))
        soft_rules = str(kr.get("soft_rules", ""))
        evidence = str(kr.get("evidence", ""))
        sw1 = str(r.get("sw1") or kr.get("sw1") or "未知")
        sw2 = str(r.get("sw2") or kr.get("sw2") or "未知")
        prev_c = float(r["prev_close"]) if pd.notna(r["prev_close"]) else np.nan
        amt20 = float(r["amt20_yi"]) if pd.notna(r["amt20_yi"]) else np.nan

        band = compute_open_band(sid, c6, prev_c)
        cap_wan, liq_tier = auction_0925_cap_wan(amt20)
        lot_min_wan = round(prev_c * 200.0 / 10000.0, 2) if (np.isfinite(prev_c) and prev_c > 0) else None

        s1_blocked_red = sid.startswith("S1") and bool(macro.get("s1_w1_shield_red"))
        non_s1_blocked_valve = (not sid.startswith("S1")) and (float(macro.get("global_valve_weight", 1.0)) == 0.0)
        already_held = (c6 in held_codes) or (sw2 in held_sw2 and sw2 != "未知")

        if ks_verd == "HARD_KILL":
            action_verdict = "PERMANENT_REJECT_HARD_KILL"
            target_wan = 0.0
            auc_wan = 0.0
            cont_wan = 0.0
        elif s1_blocked_red:
            action_verdict = "OBSERVE_ONLY_W1_SHIELD_RED"
            target_wan = 0.0
            auc_wan = 0.0
            cont_wan = 0.0
        elif non_s1_blocked_valve:
            action_verdict = "SKIP_COOLING_VALVE_0PCT"
            target_wan = 0.0
            auc_wan = 0.0
            cont_wan = 0.0
        elif cap_wan <= 0.0:
            action_verdict = "SKIP_BELOW_2YI_LIQUIDITY"
            target_wan = 0.0
            auc_wan = 0.0
            cont_wan = 0.0
        elif already_held:
            action_verdict = "SKIP_DUPLICATE_OR_SW2_CAP"
            target_wan = 0.0
            auc_wan = 0.0
            cont_wan = 0.0
        else:
            valve_scale = 1.0 if sid.startswith("S1") else float(macro.get("global_valve_weight", 1.0))
            target_wan = round(slot_budget_wan * valve_scale, 2)
            auc_wan = round(min(target_wan, cap_wan), 2)
            cont_wan = round(max(0.0, target_wan - auc_wan), 2)
            action_verdict = "READY_CONDITIONAL_LIMIT" if ks_verd == "CLEAN" else "READY_HALF_OR_WATCH_SOFT_WARN"

        rows.append({
            "strategy_id": sid,
            "card_rank": int(r["card_rank"]),
            "code": c6,
            "name": str(r.get("name", c6)),
            "sw1": sw1,
            "sw2": sw2,
            "leg_role": str(r.get("leg_role", sid)),
            "prev_close": round(prev_c, 2) if np.isfinite(prev_c) else None,
            "amt20_yi": round(amt20, 2) if np.isfinite(amt20) else None,
            "liq_tier": liq_tier,
            "ks_verdict": ks_verd,
            "ks_hard_rules": hard_rules,
            "ks_soft_rules": soft_rules,
            "ks_evidence": evidence,
            **band,
            "auction_0925_cap_wan": cap_wan,
            "min_200sh_lot_wan": lot_min_wan,
            "target_order_wan": target_wan,
            "auction_0925_order_wan": auc_wan,
            "continuous_0930_0945_split_wan": cont_wan,
            "action_verdict": action_verdict,
        })

    elapsed = round(time.time() - t0, 3)
    payload = {
        "schema_version": "instbeta_v4_premarket_card_v1",
        "isolation_guard": ISOLATION_GUARD,
        "manual_review_only": True,
        "auto_order_disabled": True,
        "as_of_dt_cst": as_of_dt_cst,
        "elapsed_sec": elapsed,
        "under_10sec_sla": bool(elapsed < 10.0),
        "peak_rss_mb": rss_mb(),
        "macro_status": macro,
        "summary": {
            "total_candidates": len(rows),
            "hard_kill_cnt": sum(1 for x in rows if x["ks_verdict"] == "HARD_KILL"),
            "soft_warn_cnt": sum(1 for x in rows if x["ks_verdict"] == "SOFT_WARN"),
            "clean_cnt": sum(1 for x in rows if x["ks_verdict"] == "CLEAN"),
            "executable_cnt": sum(1 for x in rows if x["action_verdict"].startswith("READY")),
        },
        "candidates": rows,
    }

    if out_json:
        p_j = assert_isolated_path(out_json, write=True)
        p_j.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if out_md:
        p_m = assert_isolated_path(out_md, write=True)
        p_m.write_text(render_premarket_markdown(payload), encoding="utf-8")
    return payload


import re

def _zh_clean(s: str) -> str:
    txt = str(s)
    txt = re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\1/\2/\3", txt)
    txt = re.sub(r"(\d+月)-(\d+月)", r"\1至\2", txt)
    return txt.replace("——", "，").replace("—", "，").replace("–", "至").replace(" - ", " ").replace("-", "负")


def render_premarket_markdown(payload: dict[str, Any]) -> str:
    """Render concise human-readable InstBeta V4 pre-market card (zero hyphens/dashes in prose)."""
    m = payload["macro_status"]
    s = payload["summary"]
    dt_zh = str(payload["as_of_dt_cst"]).replace("-", "/")
    w1_str = "红灯熔断（0%空仓观望）" if m["s1_w1_shield_red"] else "绿灯放行"
    lines = [
        f"# InstBeta V4 盘前自动排雷与竞价拆单操作卡（{dt_zh}）",
        "",
        f"> **核心警示**：只供人工审阅，零自动下单。实测耗时 `{payload['elapsed_sec']}s`（10秒内达标：`{payload['under_10sec_sla']}`），峰值内存 `{payload['peak_rss_mb']} MB`，与 V22.0 游资系统彻底物理隔离。",
        "",
        f"**今日总结论**：`S1` 周频宏观水池盾牌 W1 为 **{w1_str}**，全局快速重启覆写为 `{m['wave10a_fast_reentry_override']}`，共筛查 `{s['total_candidates']}` 只候选标的，当场硬排雷剔除 **`{s['hard_kill_cnt']}`** 只、`SOFT_WARN` 提示 `{s['soft_warn_cnt']}` 只、可观察清洁标的 `{s['clean_cnt']}` 只、实际可下单 `{s['executable_cnt']}` 只。",
        "",
        "## 一、宏观风控闸门与排雷汇总",
        "",
        "| 维度 | 最新读数 | 阈值规则 | 裁决 |",
        "| :--- | :--- | :--- | :--- |",
        f"| 信号日期与目标开盘 | {str(m['signal_eod_date']).replace('-', '/')} 收盘 / {dt_zh} | 严格 PIT（点时点）与 09:20 前公告截断 | 生效 |",
        f"| S1 周频水池盾 W1 | 12个月注入 `{m['wp_inject_12m_pct']}%`，净水池 `{_zh_clean(m['wp_net_waterpool_12m'])}` | 注入 `< 1.95%` 且净水池 `< 0` 触发熔断 | **{w1_str}** |",
        f"| 全局冷却阀与快速重启 | 沪深300涨 `{_zh_clean(m['csi300_cc_ret_pct'])}%`，V3 评分 `{m['v3_score_eod']}` | 冷却阀豁免 S1，仅约束 S2 与 S3 | 覆写 `{m['wave10a_fast_reentry_override']}`（非 S1 权重 `{int(m['global_valve_weight']*100)}%`） |",
        "",
        "## 二、逐票排雷裁决与 09:25 竞价拆单指引",
        "",
        "| 策略 | 序号 | 代码与名称 | 行业 | 排雷裁决与规则 | 前收 | 甜区买价 | 硬放弃线 | Mode C 回踩 | 09:25 单笔上限 | 09:30 至 09:45 拆单 | 操作指令 |",
        "| :--- | ---: | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in payload["candidates"]:
        rule_txt = _zh_clean(r["ks_hard_rules"] or r["ks_soft_rules"] or "无")
        verd_txt = f"{r['ks_verdict']} ({rule_txt})" if rule_txt != "无" else r["ks_verdict"]
        sweet_s = f"{r['sweet_lo_px']} 至 {r['sweet_hi_px']}" if r["sweet_lo_px"] else "无"
        abort_s = f"{r['hard_abort_px']}" if r["hard_abort_px"] else "无"
        mc_s = f"{r['mode_c_dip_px']}" if r["mode_c_dip_px"] else "不适用"
        auc_cap = f"{r['auction_0925_cap_wan']}万 ({r['liq_tier']})"
        split_s = f"{r['continuous_0930_0945_split_wan']}万" if r["continuous_0930_0945_split_wan"] > 0 else "0万"
        act_zh = {
            "PERMANENT_REJECT_HARD_KILL": "永久剔除 (HARD_KILL)",
            "OBSERVE_ONLY_W1_SHIELD_RED": "观察 0% (W1 红灯)",
            "SKIP_COOLING_VALVE_0PCT": "观望 0% (冷却阀)",
            "SKIP_BELOW_2YI_LIQUIDITY": "剔除 (<2亿流动性)",
            "SKIP_DUPLICATE_OR_SW2_CAP": "跳过 (重仓/同SW2上限)",
            "READY_CONDITIONAL_LIMIT": f"09:25 挂 {r['auction_0925_order_wan']}万",
            "READY_HALF_OR_WATCH_SOFT_WARN": f"软警示减半挂 {r['auction_0925_order_wan']}万",
        }.get(r["action_verdict"], r["action_verdict"])
        lines.append(
            f"| {r['strategy_id']} | {r['card_rank']} | {r['code']} {r['name']} | {r['sw1']}/{r['sw2']} | {verd_txt} | "
            f"{r['prev_close']} | {sweet_s} | {abort_s} | {mc_s} | {auc_cap} | {split_s} | {act_zh} |"
        )

    lines.extend([
        "",
        "## 三、开盘执行与滑点硬纪律",
        "",
        "1. **三类甜区与禁追红线**：主板 `10cm` 甜区为 `负2.0% 至 +2.0%`；创业板与科创板 `20cm` 甜区为 `负2.0% 至 +4.0%`；`S1` 专属甜区为 `负2.5% 至 +4.0%`，开盘落在 `+4.0% 至 +5.0%` 转 `Mode C` 挂 `T+1` 至 `T+3` 回踩前收 `+2.0%` 限价低吸单，开盘超过 `+5.0%` 坚决放弃，全策略严禁 `Mode B` 尾盘追买。",
        "2. **竞价拆单上限（`< 15 bps` 冲击成本）**：按 `amt20` 四档限制 `09:25` 单笔申报，`2 至 5 亿` 限 `7.2 万元`，`5 至 10 亿` 限 `20.6 万元`，`10 至 20 亿` 限 `46.4 万元`，`20 亿以上` 限 `151.3 万元`。超出部分必须在 `09:30 至 09:45` 连续竞价期间按甜区限价分批拆单执行。",
    ])
    kills = [r for r in payload["candidates"] if r["ks_verdict"] == "HARD_KILL"]
    if kills:
        lines.append("3. **今日硬排雷拦截清单**：" + "；".join(f"`{x['code']} {x['name']}` 命中 `{x['ks_hard_rules']}`（{_zh_clean(x['ks_evidence'])}）" for x in kills) + "。")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="InstBeta V4 Pre-Market Risk Guard & Order Card Generator")
    ap.add_argument("--s1", default="", help="S1 candidates CSV/JSON")
    ap.add_argument("--s2", default="", help="S2 candidates CSV/JSON")
    ap.add_argument("--s3", default="", help="S3 candidates CSV/JSON")
    ap.add_argument("--dt", default="2026-11-30 09:25:00", help="Target pre-market CST datetime")
    ap.add_argument("--slot-wan", type=float, default=20.0, help="Target single slot size (10k RMB)")
    ap.add_argument("--ledger", default=str(LIVE_DIR / "instbeta_v4_shadow_ledger.json"), help="Optional shadow ledger JSON")
    ap.add_argument("--out-md", default="", help="Output Markdown card path")
    ap.add_argument("--out-json", default="", help="Output JSON card path")
    args = ap.parse_args()

    inputs: list[tuple[str, str | Path]] = []
    if args.s1:
        inputs.append(("S1", args.s1))
    if args.s2:
        inputs.append(("S2", args.s2))
    if args.s3:
        inputs.append(("S3", args.s3))
    assert inputs, "At least one of --s1 / --s2 / --s3 must be provided"
    res = generate_premarket_card(
        candidate_inputs=inputs, as_of_dt_cst=args.dt, slot_budget_wan=args.slot_wan,
        shadow_ledger_path=args.ledger, out_md=(args.out_md or None), out_json=(args.out_json or None),
    )
    print(f"[PREMARKET GUARD] dt={res['as_of_dt_cst']} | cands={res['summary']['total_candidates']} | hard_kill={res['summary']['hard_kill_cnt']} | elapsed={res['elapsed_sec']}s | RSS={res['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
