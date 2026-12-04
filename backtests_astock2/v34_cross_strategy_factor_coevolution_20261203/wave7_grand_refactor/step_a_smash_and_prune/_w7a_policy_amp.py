#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_policy_amp.py — Strictly causal Policy Super-Amplifier context & theme/SW2 matching."""
from __future__ import annotations

import bisect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _w7a_common import SIM_DIR, W2B_DIR, assert_no_fwd

MASTER_EVENTS_PQ = Path("/Users/huaichuaibeimeng/claude-projects/output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet")

# Static a-priori mapping from policy named_sectors keywords to SW2 / sub-theme keywords
POL_SECTOR_KEYWORDS = {
    "TECH": ("半导体", "芯片", "算力", "光通信", "光模块", "通信", "计算机", "软件", "IT服务", "电子", "消费电子", "自动化", "机器人", "军工", "航天", "AI", "人工智能", "大模型", "云计算", "数据中心", "光学", "元件", "科创", "智能", "SEMI", "CHIP", "COMPUTE", "ROBOT", "OPTICAL", "CPO", "SPACE", "CYBER", "DATA_ELEMENT", "HUAWEI", "IC_DESIGN", "MEMORY", "PCB", "AUTOMATION", "DEFENSE", "EVTOL", "QUANTUM", "LIQUID_COOL", "FIBER", "MLCC"),
    "BROKER": ("证券", "多元金融", "金融科技", "互联网金融", "互联金融", "BROKER", "FINTECH"),
    "NEV_BIO": ("电池", "光伏", "风电", "电网", "电力", "新能源", "储能", "汽车", "制药", "医药", "医疗", "生物", "BATTERY", "SOLAR", "WIND", "PHARMA", "MEDTECH", "CXO", "EV_OEM", "AUTO"),
    "SOE_DIV": ("银行", "煤炭", "石油", "公用事业", "建筑", "电力", "交运", "航运", "铁路", "高速公路"),
    "CONS_RE": ("房地产", "建材", "家电", "食品", "饮料", "零售", "旅游", "消费", "家居"),
}


def load_causal_policy_context(dates: np.ndarray, cutoff: str = "2026-12-02") -> dict[str, Any]:
    """Build strictly causal daily policy arrays <= cutoff (zero future columns, 2024-12-31 trunc == exact)."""
    cal = [str(d) for d in dates if str(d) <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}

    me = pd.read_parquet(MASTER_EVENTS_PQ)
    # Physical strip of any forward / subsequent-policy columns
    causal_cols = [c for c in me.columns if not any(k in c for k in ("ret_", "fwd", "subseq", "min_policy", "has_policy_within", "pos_cluster", "entry_"))]
    me = me[causal_cols].copy()
    me["ev_d"] = me["event_date"].astype(str).str[:10]
    me = me[me["ev_d"] <= cutoff].copy()

    # Map each event strictly to its first causal tradable close day (after release):
    # BMO/INTRADAY on day d -> known by EOD d (tradable_date or d); AMC/WEEKEND_HOLIDAY -> known before open of tradable_date (>= next day), i.e., effective at tradable_date's EOD or prev close!
    # Wait: if an event is AMC on day d, its tradable_date is d_next; at d's close (15:00) it's not out yet unless <= 17:30/21:00; by d_next 09:25 it IS known!
    # For strict causality across both EOD & T+1 09:25: use tradable_date as eff_open_date (known at T+1 09:25 on tradable_date), and if BMO/INTRADAY it's already known at event_date!
    ev_eff_idx = []
    for r in me.itertuples(index=False):
        ed = str(r.ev_d)
        slot = str(getattr(r, "release_slot", "AMC"))
        td = str(getattr(r, "tradable_date", ""))[:10]
        # Safe causal date when signal is definitely published before 09:25 open of td (for AMC/WE) or EOD of ed (for BMO/INTRA)
        pub_d = ed if slot in ("BMO", "INTRADAY") else (td if td and td != "PENDING_NEXT_OPEN" else ed)
        if pub_d > cutoff:
            continue
        ti = bisect.bisect_left(cal, pub_d)
        if 0 <= ti < T:
            ev_eff_idx.append((ti, r))

    rescue_1d = np.zeros(T, dtype=np.float32)
    tech_1d = np.zeros(T, dtype=np.float32)
    liq_1d = np.zeros(T, dtype=np.float32)
    brk_1d = np.zeros(T, dtype=np.float32)
    re_1d = np.zeros(T, dtype=np.float32)
    crack_1d = np.zeros(T, dtype=np.float32)
    any_1d = np.zeros(T, dtype=np.float32)

    top_auth = {"POLITBURO", "CENTRAL_FIN_CONF", "CENTRAL_ECON_CONF", "FSDC_VICE_PREMIER",
                "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "PBOC_HARD_TOOL",
                "HUIJIN_NATIONAL_TEAM", "JOINT_MINISTRY_SCIO"}
    for ti, r in ev_eff_idx:
        auth = 1.5 if str(getattr(r, "authority_level", "")) in top_auth else 1.0
        jm = 1.3 if bool(getattr(r, "is_joint_ministry", False)) else 1.0
        wt = auth * jm
        any_1d[ti] += wt
        rescue_1d[ti] += float(getattr(r, "market_rescue_signal", 0) or 0) * wt
        tech_1d[ti] += float(getattr(r, "tech_innovation_support", 0) or 0) * wt
        liq_1d[ti] += float(getattr(r, "liquidity_long_term_capital", 0) or 0) * wt
        brk_1d[ti] += float(getattr(r, "brokerage_investment_bank", 0) or 0) * wt
        re_1d[ti] += float(getattr(r, "ma_restructuring_support", 0) or 0) * wt
        crack_1d[ti] += float(getattr(r, "speculation_fraud_crackdown", 0) or 0) * wt

    def _roll_sum(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
        hi = np.arange(1, T + 1)
        lo = np.maximum(0, hi - w)
        return (cs[hi] - cs[lo]).astype(np.float32)

    # Also load official S1 trigger dates (from pool_s1 <= cutoff) strictly causally!
    p_s1 = [pd.read_parquet(W2B_DIR / "_cache/pool_s1_isval.parquet", columns=["date", "sw2", "pol_sc", "sc_C_sector_leader"])]
    if cutoff > "2025-06-30":
        p_s1.append(pd.read_parquet(W2B_DIR / "_cache/pool_s1_vault.parquet", columns=["date", "sw2", "pol_sc", "sc_C_sector_leader"]))
    df_s1 = pd.concat(p_s1, ignore_index=True)
    df_s1 = df_s1[df_s1["date"].astype(str) <= cutoff].copy()
    assert_no_fwd(df_s1)

    s1_trig_1d = np.zeros(T, dtype=np.float32)
    s1_sw2_by_t: dict[int, set[str]] = {}
    s1_pol_by_td: dict[tuple[int, str], float] = {}
    for ds, g in df_s1[df_s1["sc_C_sector_leader"] >= 125.0].groupby("date"):
        ti = d2i.get(str(ds), -1)
        if ti >= 0:
            s1_trig_1d[ti] = 1.0
            s1_sw2_by_t[ti] = set(g["sw2"].astype(str))
    for r in df_s1.itertuples(index=False):
        ti = d2i.get(str(r.date), -1)
        if ti >= 0:
            k = (ti, str(r.sw2))
            s1_pol_by_td[k] = max(s1_pol_by_td.get(k, 0.0), float(r.pol_sc or 0.0))

    return {
        "dates": np.array(cal, dtype="<U10"),
        "d2i": d2i,
        "any_5d": _roll_sum(any_1d, 5),
        "any_10d": _roll_sum(any_1d, 10),
        "rescue_5d": _roll_sum(rescue_1d, 5),
        "rescue_10d": _roll_sum(rescue_1d, 10),
        "tech_5d": _roll_sum(tech_1d, 5),
        "tech_10d": _roll_sum(tech_1d, 10),
        "liq_5d": _roll_sum(liq_1d, 5),
        "brk_5d": _roll_sum(brk_1d, 5),
        "re_5d": _roll_sum(re_1d, 5),
        "crack_5d": _roll_sum(crack_1d, 5),
        "s1_trig_5d": _roll_sum(s1_trig_1d, 5),
        "s1_trig_10d": _roll_sum(s1_trig_1d, 10),
        "s1_trig_15d": _roll_sum(s1_trig_1d, 15),
        "s1_sw2_by_t": s1_sw2_by_t,
        "s1_pol_by_td": s1_pol_by_td,
    }


def score_policy_amplifier_for_df(
    df: pd.DataFrame,
    pol_ctx: dict[str, Any],
    date_col: str = "sig_date",
    sector_col: str = "sw2",
) -> pd.DataFrame:
    """Compute causal Policy Super-Amplifier features aligned to `df[date_col]` (known at T+1 open!)."""
    n = len(df)
    d2i = pol_ctx["d2i"]
    dates_s = df[date_col].astype(str).str[:10].to_numpy()
    secs = df[sector_col].astype(str).to_numpy() if sector_col in df.columns else np.array([""] * n)
    # Also check best_theme / best_sub_id if sw2 missing
    thms = df["best_theme"].astype(str).to_numpy() if "best_theme" in df.columns else (df["best_sub_id"].astype(str).to_numpy() if "best_sub_id" in df.columns else np.array([""] * n))

    amp_macro_5d = np.zeros(n, dtype=np.float32)
    amp_macro_10d = np.zeros(n, dtype=np.float32)
    amp_s1_win_10d = np.zeros(n, dtype=np.float32)
    amp_s1_win_15d = np.zeros(n, dtype=np.float32)
    amp_tech_match = np.zeros(n, dtype=np.float32)
    amp_crack_5d = np.zeros(n, dtype=np.float32)
    amp_pol_super = np.zeros(n, dtype=np.float32)

    s1_sw2 = pol_ctx["s1_sw2_by_t"]
    for i in range(n):
        ti = d2i.get(str(dates_s[i]), -1)
        if ti < 0:
            continue
        # Note: use ti (signal day) so entry at ti+1 open is strictly causal!
        r5 = float(pol_ctx["rescue_5d"][ti])
        r10 = float(pol_ctx["rescue_10d"][ti])
        t5 = float(pol_ctx["tech_5d"][ti])
        t10 = float(pol_ctx["tech_10d"][ti])
        l5 = float(pol_ctx["liq_5d"][ti])
        c5 = float(pol_ctx["crack_5d"][ti])
        s1_10 = float(pol_ctx["s1_trig_10d"][ti])
        s1_15 = float(pol_ctx["s1_trig_15d"][ti])

        sec_txt = f"{secs[i]} {thms[i]}"
        is_tech = any(k in sec_txt for k in POL_SECTOR_KEYWORDS["TECH"])
        is_brk = any(k in sec_txt for k in POL_SECTOR_KEYWORDS["BROKER"])
        s1_sec_hit = any((str(secs[i]) in s1_sw2.get(k, set())) for k in range(max(0, ti - 9), ti + 1))

        amp_macro_5d[i] = r5 + t5 + l5
        amp_macro_10d[i] = r10 + t10
        amp_s1_win_10d[i] = s1_10
        amp_s1_win_15d[i] = s1_15
        amp_tech_match[i] = (t10 * 1.5 if is_tech else 0.0) + (float(pol_ctx["brk_5d"][ti]) * 1.5 if is_brk else 0.0)
        amp_crack_5d[i] = c5
        amp_pol_super[i] = (
            (3.0 if s1_10 > 0 else 0.0)
            + (2.5 if s1_sec_hit else 0.0)
            + min(4.0, (r5 + l5) * 0.8)
            + min(3.5, amp_tech_match[i] * 0.7)
            - min(3.0, c5 * 0.8)
        )

    return pd.DataFrame({
        "pol_amp_macro_5d": amp_macro_5d,
        "pol_amp_macro_10d": amp_macro_10d,
        "pol_amp_s1_win10": amp_s1_win_10d,
        "pol_amp_s1_win15": amp_s1_win_15d,
        "pol_amp_tech_match": amp_tech_match,
        "pol_amp_crack_5d": amp_crack_5d,
        "pol_amp_super_score": amp_pol_super,
    }, index=df.index)
