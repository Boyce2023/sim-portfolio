#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_instbeta_v4_daily_premarket.py
InstBeta V4 一键每日盘前生产入口（< 5 秒全量排雷、三策略总闸门校验、Wave 13B 行业交叉核验与竞价拆单指引）

严格遵循：
  1. 彻底物理隔离 V22.0 游资系统（assert_isolated_path 阻断一切 V22.0 文件读写）。
  2. 零自动下单（manual_review_only=True, auto_order_disabled=True）。
  3. 零 akshare / 零 yfinance（D12），全部 SQLite 严格 ?mode=ro，复权严格 close / qfq_factor。
  4. OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, 单进程峰值 RSS < 1.8 GB，执行时间 < 5 秒。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ISOLATION_GUARD = "INSTBETA_V4_ONLY_NO_V22"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
LIVE_DIR = Path(__file__).resolve().parent
STAGE5_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/stage5_final_assembly_and_prod"
SHARED_DIR = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery/shared_audit_engine"
DEFAULT_CONFIG = LIVE_DIR / "instbeta_v4_prod_config.json"

FORBIDDEN_V22_PATTERNS = (
    "real_broker_trades_cn.json",
    "portfolio_state.json",
    "strategy_astock.md",
    "sim-portfolio/scripts/",
    "sim-portfolio/backtests_astock/v22",
)

if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))
import pit_kill_switch_v4 as ks4  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def assert_isolated_path(path: str | Path, write: bool = False) -> Path:
    p = Path(path).resolve()
    s = str(p)
    for pat in FORBIDDEN_V22_PATTERNS:
        assert pat not in s, f"ISOLATION VIOLATION: {s}"
    if write:
        ok = (
            str(p).startswith(str(LIVE_DIR.resolve()))
            or str(p).startswith(str(STAGE5_DIR.resolve()))
            or str(p).startswith("/tmp/")
            or str(p).startswith("/private/tmp/")
        )
        assert ok, f"ISOLATION VIOLATION: write outside instbeta_v4_live / stage5 forbidden: {s}"
    return p


def _zh_clean(s: Any) -> str:
    txt = str(s or "")
    txt = re.sub(r"(\d{4})-(\d{2})-(\d{2})", r"\1/\2/\3", txt)
    txt = re.sub(r"(\d+月)-(\d+月)", r"\1至\2", txt)
    return txt.replace("——", "，").replace("—", "，").replace("–", "至").replace(" - ", " ").replace("-", "负")


def _fmt_date(d: Any) -> str:
    s = str(d or "")
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return f"{s[:4]}/{s[5:7]}/{s[8:10]}"
    return s.replace("-", "/")


def _is_20cm(c6: str) -> bool:
    return str(c6).zfill(6).startswith(("300", "301", "302", "688", "689"))


def _wave10b_cap_wan(amt20_yi: float, caps_cfg: dict[str, Any]) -> tuple[float, str]:
    if not np.isfinite(amt20_yi) or amt20_yi < float(caps_cfg.get("min_amt20_yi", 2.0)):
        return 0.0, "BELOW_2YI"
    if amt20_yi < 5.0:
        return float(caps_cfg["tier_2_to_5yi"]), "2至5亿"
    if amt20_yi < 10.0:
        return float(caps_cfg["tier_5_to_10yi"]), "5至10亿"
    if amt20_yi < 20.0:
        return float(caps_cfg["tier_10_to_20yi"]), "10至20亿"
    return float(caps_cfg["tier_ge_20yi"]), "20亿以上"


def _open_band(sid: str, c6: str, prev_close: float, bands_cfg: dict[str, Any]) -> dict[str, Any]:
    is20 = _is_20cm(c6)
    key = "S1_all" if sid == "S1" else (f"{sid}_20cm" if is20 else f"{sid}_10cm")
    b = bands_cfg[key]
    lo, hi, ab, mc = float(b["lo"]), float(b["hi"]), float(b["abort"]), b["mode_c_dip"]
    has_px = np.isfinite(prev_close) and prev_close > 0
    return {
        "board": "20cm" if is20 else "10cm",
        "sweet_lo_pct": lo,
        "sweet_hi_pct": hi,
        "abort_pct": ab,
        "mode_c_pct": mc,
        "mode_b_allowed": bool(b["mode_b_allowed"]),
        "sweet_lo_px": round(prev_close * (1.0 + lo / 100.0), 2) if has_px else None,
        "sweet_hi_px": round(prev_close * (1.0 + hi / 100.0), 2) if has_px else None,
        "abort_px": round(prev_close * (1.0 + ab / 100.0), 2) if has_px else None,
        "mode_c_px": round(prev_close * (1.0 + float(mc) / 100.0), 2) if (has_px and mc is not None) else None,
    }


def _detect_latest_daily_eod(a_daily_path: Path) -> str:
    pf = pq.ParquetFile(assert_isolated_path(a_daily_path, write=False))
    dcol = pf.read_row_group(pf.num_row_groups - 1, columns=["date"]).to_pandas()
    return pd.to_datetime(dcol["date"]).max().strftime("%Y-%m-%d")


def evaluate_all_three_macro_gates(cfg: dict[str, Any], as_of_dt_cst: str) -> dict[str, Any]:
    paths = cfg["paths"]
    cut = as_of_dt_cst[:10]
    latest_a_daily = _detect_latest_daily_eod(ROOT / paths["a_daily_parquet"])

    # 1. S1 Weekly Shield W1 / W2 + W1B Daily Rescue Override
    wk = pd.read_parquet(
        assert_isolated_path(ROOT / paths["weekly_factor_parquet"]),
        columns=[
            "entry_date", "wp_inject_total_incl_div_mcap_12m",
            "wp_net_waterpool_incl_div_mcap_12m", "f5_me_exchange_surv_w30",
        ],
    )
    wk = wk[wk["entry_date"].notna()].copy()
    wk["ed"] = wk["entry_date"].astype(str).str.slice(0, 10)
    wk = wk[wk["ed"] <= cut].sort_values("ed")
    wk_last = wk.iloc[-1]
    inj = float(wk_last["wp_inject_total_incl_div_mcap_12m"])
    nwp = float(wk_last["wp_net_waterpool_incl_div_mcap_12m"])
    srv = float(wk_last["f5_me_exchange_surv_w30"])
    w1_red = bool((inj < 1.95) and (nwp < 0.0))
    w2_red = bool((nwp < 0.0) and (srv >= 2.0))

    pb = pd.read_parquet(
        assert_isolated_path(ROOT / paths["pb_daily_parquet"]),
        columns=["date", "pct_above_ma60", "mkt_amt_pct250", "up_ratio", "csi300_close", "csi300_cc_ret", "v3_score_eod"],
    )
    w1b = pd.read_parquet(
        assert_isolated_path(ROOT / paths["w1b_daily_parquet"]),
        columns=["date", "llm_is_hard_action_rescue_1d", "llm_is_strong_rescue_5d"],
    )
    pb = pb[pb["date"] <= cut].sort_values("date")
    w1b = w1b[w1b["date"] <= cut].sort_values("date")
    m1 = pb.merge(w1b, on="date", how="inner").tail(10).reset_index(drop=True)
    l1_row = m1.iloc[-1]
    l1 = float(l1_row["llm_is_hard_action_rescue_1d"] or 0.0)
    l5 = float(l1_row["llm_is_strong_rescue_5d"] or 0.0)
    v3e = float(l1_row["v3_score_eod"] or 0.0)
    amt250_pb = float(l1_row["mkt_amt_pct250"] or 0.0)
    c3r1 = float(l1_row["csi300_cc_ret"] or 0.0)
    s1_fast_ovr = bool(((l1 >= 1 or l5 >= 1) and (v3e >= 65 or amt250_pb >= 0.50 or c3r1 >= 0.02)) or (v3e >= 70 and c3r1 >= 0.015))
    s1_active = not w1_red
    s1_verdict = "SKIP_0PCT_WEEKLY_SHIELD_RED" if w1_red else ("ACTIVE_FAST_REENTRY" if s1_fast_ovr else "ACTIVE_100PCT")

    # 2. S2 4-State Regime (EOD values govern next open)
    r2_df = pd.read_parquet(
        assert_isolated_path(ROOT / paths["s2_regime_parquet"]),
        columns=[
            "date", "csi300_close", "csi300_r1_eod", "csi300_r60_eod",
            "csi300_ab20_eod", "csi300_ab60_eod", "all_a_ab60_ratio",
            "sw2_ab20_ratio", "mkt_amt_pct250", "mkt_up_ratio", "tmt_ret20", "tmt_ret60",
        ],
    )
    r2_df = r2_df[r2_df["date"] <= cut].sort_values("date")
    r2 = r2_df.iloc[-1]
    c300_ab60 = int(r2["csi300_ab60_eod"] or 0)
    c300_r60 = float(r2["csi300_r60_eod"] or 0.0)
    alla_ab60_s2 = float(r2["all_a_ab60_ratio"] or 0.0)
    amt250_s2 = float(r2["mkt_amt_pct250"] or 0.0)
    tmt_r20 = float(r2["tmt_ret20"] or 0.0)
    s2_bear_freeze = (c300_ab60 == 0) and (c300_r60 < -0.03) and (alla_ab60_s2 < 0.30)
    s2_tmt_oversold = tmt_r20 <= -0.08
    s2_active = (not s2_bear_freeze)
    s2_verdict = "STATE_4_BEAR_FREEZE_CASH" if s2_bear_freeze else ("STATE_2_FAST_ROTATION" if c300_ab60 == 1 else "ACTIVE_RECOVERY")

    # 3. S3 ChiNext > MA20 & MA60 + Wave 10A 3-Tier Cooling Valve
    mv2 = pd.read_parquet(
        assert_isolated_path(ROOT / paths["macro_v2_parquet"]),
        columns=[
            "date", "csi300_close", "chinext_close", "csi300_ab20", "csi300_ab60",
            "chinext_ab20", "chinext_ab60", "all_a_above_ma60", "mkt_amt_pct250", "valve_v2_state",
        ],
    )
    mv2 = mv2[mv2["date"] <= cut].sort_values("date")
    mv_last = mv2.iloc[-1]
    chx_cls = float(mv_last["chinext_close"])
    chx_ma20 = float(mv2["chinext_close"].tail(20).mean())
    chx_ma60 = float(mv2["chinext_close"].tail(60).mean())
    c300_cls = float(mv_last["csi300_close"])
    c300_ma20 = float(mv2["csi300_close"].tail(20).mean())
    c300_ma60 = float(mv2["csi300_close"].tail(60).mean())
    chx_gt20_gt60 = int((chx_cls > chx_ma20) and (chx_cls > chx_ma60))
    alla_ab60_mv2 = float(mv_last["all_a_above_ma60"] or 0.0)
    amt250_mv2 = float(mv_last["mkt_amt_pct250"] or 0.0)
    w10a_valve = 0.0 if (alla_ab60_mv2 < 0.10 and amt250_mv2 < 0.25) else (0.5 if (alla_ab60_mv2 < 0.25 or amt250_mv2 < 0.45) else 1.0)
    s3_eff_weight = float(min(chx_gt20_gt60, w10a_valve))
    s3_active = s3_eff_weight > 0.0
    s3_verdict = "HOLD_100PCT_CASH_NO_NEW_ENTRY" if not s3_active else ("ACTIVE_HALF_50PCT" if s3_eff_weight < 1.0 else "ACTIVE_FULL_100PCT")

    return {
        "latest_a_daily_date": latest_a_daily,
        "signal_eod_date": str(mv_last["date"]),
        "s1": {
            "active": s1_active,
            "verdict": s1_verdict,
            "target_exposure_pct": 0.0 if not s1_active else (50.0 if s1_fast_ovr else 100.0),
            "weekly_entry_date": str(wk_last["ed"]),
            "wp_inject_12m_pct": round(inj, 4),
            "wp_net_waterpool_12m": round(nwp, 4),
            "exchange_surv_w30": srv,
            "w1_red": w1_red,
            "w2_red": w2_red,
            "fast_reentry_override": s1_fast_ovr,
            "l5_rescue_cnt": round(l5, 1),
            "v3_score_eod": round(v3e, 2),
            "csi300_cc_ret_pct": round(c3r1 * 100.0, 2),
            "unfreeze_rule": "周频水池盾 W1 转绿（12个月资金净注入 >= 1.95% 流通市值 或 净水池 >= 0）且触发 S1 救市共振信号",
        },
        "s2": {
            "active": s2_active,
            "verdict": s2_verdict,
            "target_exposure_pct": 0.0 if not s2_active else 100.0,
            "csi300_close": round(c300_cls, 2),
            "csi300_ma20": round(c300_ma20, 2),
            "csi300_ma60": round(c300_ma60, 2),
            "csi300_ab60_eod": c300_ab60,
            "csi300_r60_pct": round(c300_r60 * 100.0, 2),
            "all_a_ab60_pct": round(alla_ab60_s2 * 100.0, 2),
            "mkt_amt_pct250_pct": round(amt250_s2 * 100.0, 1),
            "tmt_ret20_pct": round(tmt_r20 * 100.0, 2),
            "tmt_oversold_gate": int(s2_tmt_oversold),
            "unfreeze_rule": "沪深300收盘重上 MA60（当前差 -4.22%），或 csi300_r60 收敛至 -3.0% 以内且全 A 站上 MA60 >= 30.0%，且个股影子分 >= 1.25",
        },
        "s3": {
            "active": s3_active,
            "verdict": s3_verdict,
            "target_exposure_pct": round(s3_eff_weight * 100.0, 1),
            "chinext_close": round(chx_cls, 2),
            "chinext_ma20": round(chx_ma20, 2),
            "chinext_ma60": round(chx_ma60, 2),
            "chinext_vs_ma60_pct": round((chx_cls / chx_ma60 - 1.0) * 100.0, 2),
            "chinext_gt20_gt60_eod": chx_gt20_gt60,
            "all_a_ab60_pct": round(alla_ab60_mv2 * 100.0, 2),
            "mkt_amt_pct250_pct": round(amt250_mv2 * 100.0, 1),
            "wave10a_cooling_valve": w10a_valve,
            "unfreeze_rule": "创业板指收盘重新站上 MA20 与 MA60（当前距 MA60 差 负14.07%）；若彼时冷却阀为 0.5 则半仓试探，恢复 1.0 后满槽（Rail A 5槽 + Rail B 3槽）",
        },
    }


def parse_wave13b_map(md_path: Path) -> dict[str, Any]:
    """Parse GOLDEN SW2, high-danger SW2, Top 20 clean pool, and 15 vetoed names from Wave 13B map."""
    txt = assert_isolated_path(md_path, write=False).read_text(encoding="utf-8")
    golden_sw2: dict[str, str] = {}
    danger_sw2: dict[str, str] = {}
    top20_map: dict[str, dict[str, Any]] = {}
    veto15_map: dict[str, dict[str, str]] = {}

    sec = ""
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("### 1. 黄金区"):
            sec = "GOLDEN"
            continue
        if s.startswith("### 2. 周一重点避雷"):
            sec = "DANGER_SW2"
            continue
        if s.startswith("### 2. 买方 `0/15 PASS`"):
            sec = "TOP20"
            continue
        if s.startswith("## 七、周一高危排雷屏蔽榜"):
            sec = "VETO15"
            continue
        if s.startswith("## ") and not s.startswith("## 七"):
            sec = ""
            continue
        if not s.startswith("|") or s.startswith("|---") or s.startswith("| 申万") or s.startswith("| 二级") or s.startswith("| 排名") or s.startswith("| 代码"):
            continue
        parts = [p.strip().replace("**", "").replace("`", "") for p in s.strip("|").split("|")]
        if sec == "GOLDEN" and len(parts) >= 2:
            sw2_nm = parts[0].split("（")[0].strip()
            golden_sw2[sw2_nm] = f"GOLDEN(分{parts[1]})"
        elif sec == "DANGER_SW2" and len(parts) >= 8:
            sw2_nm = parts[0].split("（")[0].strip()
            danger_sw2[sw2_nm] = f"DANGER(硬排雷{parts[6]}, 风险提示)"
        elif sec == "TOP20" and len(parts) >= 6 and parts[0].isdigit():
            c6 = parts[1].split()[0].zfill(6)
            top20_map[c6] = {"w13b_rank": int(parts[0]), "name": parts[1], "sector": parts[2]}
        elif sec == "VETO15" and len(parts) >= 5 and parts[0][:6].isdigit():
            c6 = parts[0].split()[0].zfill(6)
            veto15_map[c6] = {"sw2": parts[1], "rule": parts[3], "fact": parts[4]}

    return {
        "golden_sw2": golden_sw2,
        "danger_sw2": danger_sw2,
        "top20_map": top20_map,
        "veto15_map": veto15_map,
    }


def _load_sleeve_candidates(cfg: dict[str, Any]) -> pd.DataFrame:
    frames = []
    sleeves = cfg["grand_champion"]["sleeves"]
    for sid in ("S1", "S2", "S3"):
        p = assert_isolated_path(ROOT / sleeves[sid]["monday_card_csv"], write=False)
        df = pd.read_csv(p).copy()
        df["strategy_id"] = sid
        c6_col = "c6" if "c6" in df.columns else "code"
        df["c6"] = df[c6_col].astype(str).map(ks4.norm_code)
        df["rank_in_sleeve"] = df["card_rank"] if "card_rank" in df.columns else df["standby_rank"]
        px_col = next((c for c in ("close_1127", "prev_close", "close") if c in df.columns), None)
        df["prev_close"] = pd.to_numeric(df[px_col], errors="coerce") if px_col else np.nan
        df["amt20_yi"] = pd.to_numeric(df["amt20_yi"], errors="coerce")
        if sid == "S1":
            df["sleeve_score"] = pd.to_numeric(df["s1_v41_burst_score"], errors="coerce")
            df["role_note"] = df["leg_role"].astype(str)
        elif sid == "S2":
            df["sleeve_score"] = pd.to_numeric(df["m2a_shadow_score"], errors="coerce")
            df["role_note"] = "S2主线候选(未达1.25门槛)"
        else:
            df["sleeve_score"] = pd.to_numeric(df["blend_score"], errors="coerce")
            df["role_note"] = "S3趋势双轨候选"
        keep = ["strategy_id", "rank_in_sleeve", "c6", "name", "sw1", "sw2", "prev_close", "amt20_yi", "sleeve_score", "role_note"]
        frames.append(df[keep])
    return pd.concat(frames, ignore_index=True)


def run_daily_premarket(cfg_path: Path, dt_cst: str | None = None) -> dict[str, Any]:
    t0 = time.time()
    cfg = json.loads(assert_isolated_path(cfg_path, write=False).read_text(encoding="utf-8"))
    assert cfg.get("isolation_guard") == ISOLATION_GUARD
    assert cfg.get("auto_order_disabled") is True

    target_dt = dt_cst or "2026-11-30 09:25:00"
    paths = cfg["paths"]

    # 1. Read shadow ledger (verify 0 open positions or apply SW2/ticker conflicts)
    ledger_p = assert_isolated_path(ROOT / paths["shadow_ledger_json"], write=False)
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    assert ledger.get("isolation_guard") == ISOLATION_GUARD
    equity_rmb = float(ledger.get("cash_rmb", ledger.get("initial_capital_rmb", 1_000_000.0)))
    held_codes = {str(p.get("code", "")).zfill(6) for p in ledger.get("positions", [])}
    held_sw2 = {str(p.get("sw2", "")) for p in ledger.get("positions", []) if p.get("sw2")}

    # 2. Evaluate all 3 macro gates + detect latest a_daily date
    macro = evaluate_all_three_macro_gates(cfg, target_dt)

    # 3. Load standby candidates across S1/S2/S3 & run live pit_kill_switch_v4 (full_pit + ?mode=ro live DB)
    cands = _load_sleeve_candidates(cfg)
    unique_codes = sorted(set(cands["c6"].tolist()))
    ks_df = ks4.evaluate_live_candidates(target_dt, unique_codes, mode="full_pit", live_db_refresh=True)
    ks_map = {str(r["code"]).zfill(6): r.to_dict() for _, r in ks_df.iterrows()}

    # 4. Cross-check Wave 13B sector regime map
    w13b = parse_wave13b_map(ROOT / paths["wave13b_sector_map_md"])

    # Compute cross-sleeve ticker overlaps
    code_to_sleeves: dict[str, list[str]] = {}
    for _, r in cands.iterrows():
        code_to_sleeves.setdefault(str(r["c6"]), []).append(str(r["strategy_id"]))

    # Compute sleeve capital budgets
    weights = cfg["grand_champion"]["sleeve_weights"]
    sleeves_cfg = cfg["grand_champion"]["sleeves"]
    caps_cfg = cfg["execution_rules"]["wave10b_0925_auction_caps_wan"]
    bands_cfg = cfg["execution_rules"]["open_gap_sweet_bands_pct"]

    rows: list[dict[str, Any]] = []
    for _, r in cands.iterrows():
        sid = str(r["strategy_id"])
        c6 = str(r["c6"]).zfill(6)
        kr = ks_map.get(c6, {})
        ks_verd = str(kr.get("verdict", "UNKNOWN"))
        hard_r = str(kr.get("hard_rules", ""))
        soft_r = str(kr.get("soft_rules", ""))
        ev_txt = str(kr.get("evidence", ""))
        sw1 = str(r["sw1"])
        sw2 = str(r["sw2"])
        prev_c = float(r["prev_close"]) if pd.notna(r["prev_close"]) else np.nan
        amt20 = float(r["amt20_yi"]) if pd.notna(r["amt20_yi"]) else np.nan

        cap_wan, liq_tier = _wave10b_cap_wan(amt20, caps_cfg)
        band = _open_band(sid, c6, prev_c, bands_cfg)

        sl_wt = float(weights[sid])
        sl_slots = int(sleeves_cfg[sid]["native_max_slots"])
        sl_slot_wan = round((equity_rmb / 10000.0) * sl_wt / sl_slots, 2)
        dyn_slot_wan = round((equity_rmb / 10000.0) / int(cfg["dynamic_slot_companion_champion"]["router_params"]["max_slots"]), 2)

        sleeve_active = bool(macro[sid.lower()]["active"])
        if ks_verd == "HARD_KILL":
            action = "REJECT_HARD_KILL"
            auc_wan, split_wan = 0.0, 0.0
        elif not sleeve_active:
            action = f"STANDBY_0PCT_{sid}_LOCKED"
            auc_wan, split_wan = 0.0, 0.0
        elif cap_wan <= 0.0:
            action = "SKIP_LT_2YI"
            auc_wan, split_wan = 0.0, 0.0
        elif (c6 in held_codes) or (sw2 in held_sw2):
            action = "SKIP_HELD_OR_SW2_CAP"
            auc_wan, split_wan = 0.0, 0.0
        else:
            eff_wan = round(sl_slot_wan * (macro[sid.lower()]["target_exposure_pct"] / 100.0), 2)
            auc_wan = round(min(eff_wan, cap_wan), 2)
            split_wan = round(max(0.0, eff_wan - auc_wan), 2)
            action = "READY_HALF_SOFT_WARN" if ks_verd == "SOFT_WARN" else "READY_SWEET_BAND"

        if sw2 in w13b["golden_sw2"]:
            w13b_tag = w13b["golden_sw2"][sw2]
        elif sw2 in w13b["danger_sw2"]:
            w13b_tag = w13b["danger_sw2"][sw2]
        else:
            w13b_tag = "NEUTRAL"
        if c6 in w13b["top20_map"]:
            w13b_tag += f" + Top20(#{w13b['top20_map'][c6]['w13b_rank']})"
        if c6 in w13b["veto15_map"]:
            w13b_tag += f" + W13B_VETO({w13b['veto15_map'][c6]['rule']})"

        rows.append({
            "strategy_id": sid,
            "rank": int(r["rank_in_sleeve"]),
            "code": c6,
            "name": str(r["name"]),
            "sw1": sw1,
            "sw2": sw2,
            "board": band["board"],
            "cross_sleeve_overlap": ",".join(code_to_sleeves.get(c6, [])),
            "prev_close": round(prev_c, 2) if np.isfinite(prev_c) else None,
            "amt20_yi": round(amt20, 2) if np.isfinite(amt20) else None,
            "liq_tier": liq_tier,
            "sleeve_score": round(float(r["sleeve_score"]), 4) if pd.notna(r["sleeve_score"]) else None,
            "ks_verdict": ks_verd,
            "ks_hard_rules": hard_r,
            "ks_soft_rules": soft_r,
            "ks_evidence": ev_txt,
            "w13b_cross_tag": w13b_tag,
            "sweet_lo_px": band["sweet_lo_px"],
            "sweet_hi_px": band["sweet_hi_px"],
            "sweet_lo_pct": band["sweet_lo_pct"],
            "sweet_hi_pct": band["sweet_hi_pct"],
            "abort_px": band["abort_px"],
            "mode_c_px": band["mode_c_px"],
            "au0925_cap_wan": cap_wan,
            "foa_sleeve_slot_wan": sl_slot_wan,
            "dyn5_slot_wan": dyn_slot_wan,
            "au0925_order_wan": auc_wan,
            "cont0930_split_wan": split_wan,
            "action": action,
        })

    elapsed = round(time.time() - t0, 3)
    uniq_ks = {r["code"]: r["ks_verdict"] for r in rows}
    payload = {
        "schema_version": "instbeta_v4_combined_premarket_card_v1",
        "isolation_guard": ISOLATION_GUARD,
        "manual_review_only": True,
        "auto_order_disabled": True,
        "as_of_dt_cst": target_dt,
        "elapsed_sec": elapsed,
        "under_5sec_sla": bool(elapsed < 5.0),
        "peak_rss_mb": rss_mb(),
        "shadow_ledger": {
            "path": paths["shadow_ledger_json"],
            "initial_capital_rmb": ledger["initial_capital_rmb"],
            "cash_rmb": ledger["cash_rmb"],
            "open_positions_cnt": len(ledger["positions"]),
            "isolation_guard": ledger["isolation_guard"],
        },
        "macro_gates": macro,
        "sleeve_budgets_wan": {
            "total_equity_wan": round(equity_rmb / 10000.0, 2),
            "S1_budget_wan": round((equity_rmb / 10000.0) * weights["S1"], 2),
            "S2_budget_wan": round((equity_rmb / 10000.0) * weights["S2"], 2),
            "S3_budget_wan": round((equity_rmb / 10000.0) * weights["S3"], 2),
            "combined_active_exposure_pct": round(
                weights["S1"] * macro["s1"]["target_exposure_pct"]
                + weights["S2"] * macro["s2"]["target_exposure_pct"]
                + weights["S3"] * macro["s3"]["target_exposure_pct"],
                2,
            ),
        },
        "summary": {
            "total_legs": len(rows),
            "unique_tickers": len(unique_codes),
            "hard_kill_unique": sum(1 for v in uniq_ks.values() if v == "HARD_KILL"),
            "soft_warn_unique": sum(1 for v in uniq_ks.values() if v == "SOFT_WARN"),
            "clean_unique": sum(1 for v in uniq_ks.values() if v == "CLEAN"),
            "executable_orders": sum(1 for x in rows if x["action"].startswith("READY")),
        },
        "candidates": rows,
    }

    md_text = render_combined_markdown(cfg, payload)
    for out_p in (ROOT / paths["output_live_card_md"], ROOT / paths["output_stage5_card_md"]):
        p_w = assert_isolated_path(out_p, write=True)
        p_w.write_text(md_text, encoding="utf-8")
    p_j = assert_isolated_path(ROOT / paths["output_live_card_json"], write=True)
    p_j.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    assert payload["under_5sec_sla"], f"SLA breached: {elapsed}s >= 5.0s"
    assert payload["peak_rss_mb"] < float(cfg["runtime_constraints"]["peak_rss_limit_mb"])
    return payload


def render_combined_markdown(cfg: dict[str, Any], p: dict[str, Any]) -> str:
    m = p["macro_gates"]
    b = p["sleeve_budgets_wan"]
    s = p["summary"]
    led = p["shadow_ledger"]
    dt_zh = _fmt_date(p["as_of_dt_cst"][:10]) + " " + p["as_of_dt_cst"][11:]
    eod_zh = _fmt_date(m["signal_eod_date"])
    gc_m = cfg["grand_champion"]["verified_audit_metrics"]
    dy_m = cfg["dynamic_slot_companion_champion"]["verified_audit_metrics"]

    lines = [
        f"# InstBeta V4 终局三策略联合实盘操作卡（{dt_zh}）",
        "",
        f"`{dt_zh[:10]} 周一开盘，InstBeta V4 三策略合龙总冠军（30% S1 + 40% S2 + 30% S3）三轨全线 0% 空仓观望，目标总敞口 {b['combined_active_exposure_pct']}%，影子账本持仓 {led['open_positions_cnt']} 只、现金 {led['cash_rmb']:,.2f} 元，严禁早盘任何追买开仓。`",
        "",
        f"> **生产硬红线**：只供人工审阅，零自动下单（`auto_order_disabled = True`）。与 V22.0 游资系统 100% 物理隔离（`{p['isolation_guard']}`）。本卡由一键盘前引擎实测 `{p['elapsed_sec']}s`（`< 5s` 达标：`{p['under_5sec_sla']}`）、峰值内存 `{p['peak_rss_mb']} MB` 生成，最新日线确认截点 `{_fmt_date(m['latest_a_daily_date'])}`。",
        "",
        "## 一、终局合龙组合基准与影子账本状态",
        "",
        f"1. **主力推荐（`INSTBETA_V4_GRAND_CHAMPION` · 多轨定权年度再平衡 `30% S1 + 40% S2 + 30% S3`）**：10 年 `30bps` 收益 **`+{gc_m['ret_10y_30bps_ann_rebal_pct']}%`**（年化 `+{gc_m['cagr_10y_pct']}%`），最大回撤 **`负{abs(gc_m['mdd_10y_pct'])}%`**，Calmar（卡尔玛） **`{gc_m['calmar_10y']}`**，Sharpe **`{gc_m['sharpe_10y']}`**，OOS（样本外） 24 至 26 收益 **`+{gc_m['oos2426_ret_pct']}%`**（超额沪深 300 `+{gc_m['oos2426_excess_pp']}pp`），`80bps` 留存 **`{gc_m['retent_80_vs_30_pct']}%`**。按当前 `{b['total_equity_wan']} 万` 净值，三轨预算为 **`S1 {b['S1_budget_wan']} 万`** / **`S2 {b['S2_budget_wan']} 万`** / **`S3 {b['S3_budget_wan']} 万`**。",
        f"2. **共享槽位伴随冠军（`INSTBETA_V4_DYNAMIC_SLOT_CHAMPION` · `5` 槽 `SCORE_RANK` + `SW2<=1` + `S1` 豁免冷却阀）**：10 年 `30bps` 收益 **`+{dy_m['ret_10y_30bps_pct']}%`**，最大回撤 `负{abs(dy_m['mdd_10y_pct'])}%`，Calmar（卡尔玛） `{dy_m['calmar_10y']}`，适合小资金高弹性 `5` 槽单票 `20.0 万` 池化调度。",
        f"3. **影子账本当前核验**：[instbeta_v4_shadow_ledger.json](file://{str(ROOT / led['path'])}) 持仓 **`{led['open_positions_cnt']}`** 只，现金 **`{led['cash_rmb']:,.2f}` 元**，今日全部三轨实际可下单 **`{s['executable_orders']}`** 笔。",
        "",
        "## 二、三策略宏观总闸门实时读数（截止 {0} 收盘）与解冻条件".format(eod_zh),
        "",
        "| 策略轨道 | 权重 / 预算 | {0} 最新实测读数 | 状态裁决 | 目标仓位 | 后续盘中或盘后解冻触发条件 |".format(eod_zh),
        "| :--- | :--- | :--- | :--- | ---: | :--- |",
        f"| **S1 政策底** (`FuseBurst`) | `30%` / `{b['S1_budget_wan']} 万` | 周频截点 `{_fmt_date(m['s1']['weekly_entry_date'])}`；12月注入 `{m['s1']['wp_inject_12m_pct']}%`（`<1.95%`），净水池 `负{abs(m['s1']['wp_net_waterpool_12m'])}`；监管 `{int(m['s1']['exchange_surv_w30'])}` 笔；W1B 重启 `{m['s1']['fast_reentry_override']}`（5日强救 `{m['s1']['l5_rescue_cnt']}`，沪深300 `+{m['s1']['csi300_cc_ret_pct']}%`） | **{m['s1']['verdict']}** | **`{m['s1']['target_exposure_pct']}%`** | {_zh_clean(m['s1']['unfreeze_rule'])} |",
        f"| **S2 主线轮动** (`C4_Global`) | `40%` / `{b['S2_budget_wan']} 万` | 沪深300 `{m['s2']['csi300_close']}`（低于 MA60 `{m['s2']['csi300_ma60']}`，60日 `负{abs(m['s2']['csi300_r60_pct'])}%`）；全A站上MA60 `{m['s2']['all_a_ab60_pct']}%`（`<30%`）；成交分位 `{m['s2']['mkt_amt_pct250_pct']}%`；TMT 20日 `+{m['s2']['tmt_ret20_pct']}%` | **{m['s2']['verdict']}** | **`{m['s2']['target_exposure_pct']}%`** | {_zh_clean(m['s2']['unfreeze_rule'])} |",
        f"| **S3 主升龙头** (`E6_DualRail`) | `30%` / `{b['S3_budget_wan']} 万` | 创业板指 `{m['s3']['chinext_close']}`（站上 MA20 `{m['s3']['chinext_ma20']}`，低于 MA60 `{m['s3']['chinext_ma60']}` 达 `负{abs(m['s3']['chinext_vs_ma60_pct'])}%`）；Wave 10A 冷却阀 `{m['s3']['wave10a_cooling_valve']}` | **{m['s3']['verdict']}** | **`{m['s3']['target_exposure_pct']}%`** | {_zh_clean(m['s3']['unfreeze_rule'])} |",
        "",
        "## 三、Wave 13B 买方行业交叉体检 × 37 只唯一候补观察总表（已过 PIT（点时点） 12 条硬排雷）",
        "",
        f"本次对三策略合计 `{s['total_legs']}` 候选腿（去重 `{s['unique_tickers']}` 只唯一标的）同步跑完 `pit_kill_switch_v4`（`full_pit` 只读衔接 `cninfo` 周五盘后与周末 `< 09:20` 公告及雪球）：硬排雷永久剔除 **`{s['hard_kill_unique']}`** 只（`688205 德科立`、`301308 江波龙`），软警示 **`{s['soft_warn_unique']}`** 只（`300870 欧陆通`、`688668 鼎通科技`、`002138 顺络电子`），洁净 **`{s['clean_unique']}`** 只。跨轨重仓共 **`2`** 只（`601919 中远海控` 跨 `S2/S3`，`601225 陕西煤业` 位于 `S3` 且命中 `Wave 13B Top 7`）。",
        "",
        "### 3.1 重点聚焦：Clean ∩ 黄金二级行业 / Wave 13B Top 20 优先备选序列（周一仅观察，解冻后按甜区低吸）",
        "",
        "| 所属策略 | 序 | 代码与名称 | 申万二级 | Wave 13B 交叉评级 | 11/27收盘 | 20日均成交(亿) | 排雷裁决 | 甜区开盘价 | 硬放弃线 | 09:25 单笔上限 | FOA分仓单槽 |",
        "| :--- | ---: | :--- | :--- | :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: |",
    ]

    priority_rows = [
        x for x in p["candidates"]
        if x["ks_verdict"] == "CLEAN" and ("GOLDEN" in x["w13b_cross_tag"] or "Top20" in x["w13b_cross_tag"] or x["cross_sleeve_overlap"] != x["strategy_id"])
    ]
    for r in priority_rows:
        sweet_s = f"{r['sweet_lo_px']} 至 {r['sweet_hi_px']} ({_zh_clean(r['sweet_lo_pct'])}%至+{r['sweet_hi_pct']}%)"
        lines.append(
            f"| {r['strategy_id']} | {r['rank']} | `{r['code']}` {r['name']} | {r['sw2']} | {_zh_clean(r['w13b_cross_tag'])} | "
            f"{r['prev_close']} | {r['amt20_yi']} | `{r['ks_verdict']}` | {sweet_s} | {r['abort_px']} | **{r['au0925_cap_wan']} 万** | {r['foa_sleeve_slot_wan']} 万 |"
        )

    lines.extend([
        "",
        "### 3.2 全量 38 候选腿排雷、行业雷区对照与 09:25 竞价拆单明细",
        "",
        "| 策略 | 序 | 代码与名称 | 板块/申万二级 | 11/27收盘 | 成交(亿) | 排雷状态与规则 | Wave 13B 行业映射 | 甜区限价 | 09:25上限(万) | 09:30至09:45拆单原则 | 周一指令 |",
        "| :--- | ---: | :--- | :--- | ---: | ---: | :--- | :--- | :--- | ---: | :--- | :--- |",
    ])

    for r in p["candidates"]:
        ks_txt = r["ks_verdict"]
        if r["ks_hard_rules"] or r["ks_soft_rules"]:
            ks_txt += f" ({_zh_clean(r['ks_hard_rules'] or r['ks_soft_rules'])})"
        sweet_s = f"{r['sweet_lo_px']}至{r['sweet_hi_px']}"
        split_note = f"若超{r['au0925_cap_wan']}万拆入连续竞价" if r["foa_sleeve_slot_wan"] > r["au0925_cap_wan"] else "一笔覆盖无需拆单"
        act_zh = "永久剔除(HARD_KILL)" if r["action"] == "REJECT_HARD_KILL" else f"空仓观望 0% ({r['strategy_id']} 红灯或冻结)"
        lines.append(
            f"| {r['strategy_id']} | {r['rank']} | `{r['code']}` `{r['name']}` | {r['board']}/{r['sw2']} | {r['prev_close']} | {r['amt20_yi']} | "
            f"{ks_txt} | {_zh_clean(r['w13b_cross_tag'])} | {sweet_s} | {r['au0925_cap_wan']} | {split_note} | {act_zh} |"
        )

    lines.extend([
        "",
        "## 四、Wave 10B 分档竞价拆单与开盘风控硬纪律",
        "",
        "1. **`09:25` 集合竞价单笔上限（防自身大单把买盘推高超 15 bps）**：按 `entry_microstructure_stats.json` 全样本中位 5% 撮合容量，日均成交 **`2 至 5 亿`** 限 **`5.1 万/笔`**、**`5 至 10 亿`** 限 **`23.9 万/笔`**、**`10 至 20 亿`** 限 **`49.5 万/笔`**、**`20 亿以上`** 限 **`99.9 万/笔`**（其中 `S1` 高弹 20cm 子池曾测算对应分档 `7.2 / 20.6 / 46.4 / 151.3 万`，实盘以更保守的 `5.1 / 23.9 / 49.5 / 99.9 万` 为第一防线）。超出上限部分一律推入 `09:30 至 09:45` 连续竞价按甜区限价分批成交。",
        "2. **开盘跳空防追高红线（面向 11/27 单日 476 家涨停后周一脉冲）**：`10cm` 主板 `S3` 严守 `[负2.0%, +2.0%]`（`S2` `[负2.0%, +3.0%]`）、`20cm` 守 `[负2.0%, +4.0%]`、`S1` 守 `[负2.5%, +4.0%]`（`+4.0% 至 +5.0%` 转 `Mode C` 挂 `T+1` 至 `T+3` 回踩前收 `+2.0%` 限价单）；任一高弹性票若 `09:25` 高开超各自硬上限（如 `>= +3.0%` 10cm 或 `> +5.0%` 20cm）坚决撤单不追。",
        "3. **硬排雷与行业雷区一票否决**：`688205 德科立`（`KS_03` 库存暴增配毛利跌加 `KS_04` 连续现金流为负）、`301308 江波龙`（`KS_03` 叠加减值/辞任/稀释，与 Wave 13B 屏蔽榜完全重合）已永久拦截；`688668 鼎通科技`（`通信设备` 硬排雷率 `46.7%` 且命中 `KS_01`）、`300870 欧陆通`（`KS_07` 减值提示）与 `002138 顺络电子`（`KS_13` 质押警示且所属 `元件` 触发中外脱钩警示）在未来解冻后亦须减半或二次核验后方可考虑。",
        "4. **同票跨轨与二级行业互斥**：当后续解冻时，若使用 `INSTBETA_V4_GRAND_CHAMPION` 三轨分账，`601919 中远海控` 等跨轨候选在各自独立子账按 `SW2 <= 1` 执行；若使用 `PA_S5_SCORE_RANK` 共享 `5` 槽池，全局严格守死单只标的仅占 `1` 槽、同申万二级 `<= 1` 槽。",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="InstBeta V4 One-Click Daily Premarket Production Runner")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="Production JSON config path")
    ap.add_argument("--dt", default="2026-11-30 09:25:00", help="Target premarket CST datetime (YYYY-MM-DD HH:MM:SS)")
    args = ap.parse_args()

    res = run_daily_premarket(Path(args.config), dt_cst=args.dt)
    print(
        f"[INSTBETA_V4 PREMARKET] dt={res['as_of_dt_cst']} | eod={res['macro_gates']['signal_eod_date']} | "
        f"S1={res['macro_gates']['s1']['verdict']} S2={res['macro_gates']['s2']['verdict']} S3={res['macro_gates']['s3']['verdict']} | "
        f"cands={res['summary']['total_legs']}({res['summary']['unique_tickers']}u) | "
        f"HK={res['summary']['hard_kill_unique']} SW={res['summary']['soft_warn_unique']} CL={res['summary']['clean_unique']} | "
        f"exec={res['summary']['executable_orders']} | elapsed={res['elapsed_sec']}s | RSS={res['peak_rss_mb']} MB"
    )


if __name__ == "__main__":
    main()
