#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_backward_oos_2016_2020.py — Rigorous 2016-2020 Backward OOS Stress Test (Daily-Engine Parity)

Tests frozen V25.0 post-surgery lineup + ML overlays + Tier-0 五板 across:
  - Era 0 (Backward True OOS): 2016-01-04 .. 2020-12-31 (and yearly 2016..2020, Pre/Post KPL)
  - Era 1 (Training IS):       2021-01-04 .. 2024-12-31 (+ 2021-11-16..2024-12-31 V25 window)
  - Era 2 (Forward True OOS):  2025-01-02 .. 2026-11-26

Zero yfinance (D12). Read-only on all production files. SQLite ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _panel_engine as pe  # noqa: E402
import _scorers_and_ml as sm  # noqa: E402

V232_STRAT_PRIO = {
    "5board": 0,
    "3to4": 1,
    "high": 2,
    "pry": 3,
    "2to3": 4,
    "1to2": 5,
    "20cm": 6,
    "4to5": 7,
    "jiushi": 8,
}

WINDOWS = [
    ("Era0_16_20", "2016-01-04", "2020-12-31"),
    ("Y2016", "2016-01-04", "2016-12-31"),
    ("Y2017", "2017-01-01", "2017-12-31"),
    ("Y2018", "2018-01-01", "2018-12-31"),
    ("Y2019", "2019-01-01", "2019-12-31"),
    ("Y2020", "2020-01-01", "2020-12-31"),
    ("Era0a_16_18Q1", "2016-01-04", "2018-04-02"),
    ("Era0b_18Q2_20", "2018-04-03", "2020-12-31"),
    ("Era1_21_24", "2021-01-04", "2024-12-31"),
    ("Era1_V25Win", "2021-11-16", "2024-12-31"),
    ("Era2_25_26", "2025-01-02", "2026-11-26"),
    ("Y2021", "2021-01-04", "2021-12-31"),
    ("Y2022", "2022-01-01", "2022-12-31"),
    ("Y2023", "2023-01-01", "2023-12-31"),
    ("Y2024", "2024-01-01", "2024-12-31"),
    ("Y2025", "2025-01-02", "2025-12-31"),
    ("Y2026", "2026-01-01", "2026-11-26"),
]


def _merged_sort_key(r: dict[str, Any]) -> tuple:
    st = str(r.get("strategy", ""))
    tier = str(r.get("tier", ""))
    sc = float(r.get("score", 0.0))
    bh = int(r.get("buy_hhmm", 925))
    c6 = str(r.get("code6", ""))
    # Tier-S priority boost matching V23.2 merged rules (3to4_S>=102, high_S>=96, 1to2_S>=340, 2to3_S>=96)
    is_s = 1 if ("_S(" in tier or st == "5board") else 0
    return (
        V232_STRAT_PRIO.get(st, 9),
        -is_s,
        bh,
        -sc,
        c6,
    )


def sim_merged_portfolio_daily(
    strat_dfs: list[pd.DataFrame],
    cal_dts: list[str],
    bench_df: pd.DataFrame,
    arrs: dict[str, np.ndarray],
    tk_ranges: dict[str, tuple[int, int]],
    fee_bps: float = 30.0,
    swap_bps: float = 0.0,
    ret_col: str = "net_ret_030",
    mtm_col: str = "mtm_030",
    leg_col: str = "leg_details_030",
) -> dict[str, Any]:
    """
    Exact V25.0 single-slot portfolio simulator with:
      - V232 strategy priority order
      - Fangong (jiushi) D+1+ open preemption with optional swap_bps friction
      - Zero T+0 overlap, zero slot overlap, exact MTM tie-out check
    """
    parts = [d.copy() for d in strat_dfs if d is not None and not d.empty]
    if not parts:
        return {"trades_df": pd.DataFrame(), "windows": {}, "swaps": []}
    all_cands = pd.concat(parts, ignore_index=True)
    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in all_cands.to_dict("records"):
        bd = str(rec["buy_date"])[:10]
        if "2016-01-04" <= bd <= "2026-11-26":
            by_dt[bd].append(rec)

    # Pre-index row lookup by (dt, ticker) for fangong preemption exits
    dt_v = arrs["dt"]
    fee_rt = fee_bps / 10000.0
    swap_mult = 1.0 - swap_bps / 10000.0

    def _find_brow_on_dt(tk: str, dt_s: str) -> int | None:
        rg = tk_ranges.get(tk)
        if not rg:
            return None
        s_r, e_r = rg
        dts_sub = dt_v[s_r:e_r]
        pos = int(np.searchsorted(dts_sub, dt_s))
        if pos < len(dts_sub) and str(dts_sub[pos]) == dt_s:
            return s_r + pos
        return None

    eval_dts = [d for d in cal_dts if "2016-01-04" <= d <= "2026-11-26"]
    d2i_e = {d: i for i, d in enumerate(eval_dts)}
    taken: list[dict[str, Any]] = []
    swaps: list[dict[str, Any]] = []
    cur_hold: dict[str, Any] | None = None
    cur_ed = ""
    cur_eh = 0

    for bd in eval_dts:
        cands = by_dt.get(bd, [])
        if cur_hold is not None and (cur_ed < bd or (cur_ed == bd and cur_eh <= 925)):
            cur_hold = None

        # Check fangong D+1+ preemption
        if cur_hold is not None and cur_hold.get("strategy") == "jiushi" and bd > str(cur_hold["buy_date"])[:10]:
            held_c6 = set(str(cur_hold.get("code6", "")).split("|"))
            pre_pool = [
                c for c in cands
                if c.get("strategy") != "jiushi"
                and str(c.get("code6", "")) not in held_c6
                and (not bool(c.get("is_untrig", False)))
            ]
            if pre_pool:
                pre_pool.sort(key=_merged_sort_key)
                legs = cur_hold.get(leg_col) or []
                if legs:
                    leg_rets = []
                    for lg in legs:
                        k_ex = _find_brow_on_dt(lg["ticker"], bd)
                        if k_ex is None or arrs["vol"][k_ex] <= 0 or arrs["is_yizi_dt"][k_ex]:
                            # Fallback to last valid close before/at bd
                            k_ex = min(max(lg["b_row"] + 1, tk_ranges[lg["ticker"]][1] - 1), tk_ranges[lg["ticker"]][1] - 1)
                            for kk in range(tk_ranges[lg["ticker"]][0], tk_ranges[lg["ticker"]][1]):
                                if str(dt_v[kk]) <= bd and arrs["vol"][kk] > 0:
                                    k_ex = kk
                            px_adj = float(arrs["adj_c"][k_ex])
                        else:
                            px_adj = float(arrs["adj_o"][k_ex])
                        nr_l = (px_adj * swap_mult * (1.0 - fee_rt)) / float(lg["buy_adj"]) - 1.0
                        leg_rets.append(nr_l)
                    new_ret = float(np.mean(leg_rets))
                else:
                    new_ret = float(cur_hold[ret_col])

                old_pairs = list(cur_hold.get(mtm_col) or [])
                kept = [(d_p, m_p) for d_p, m_p in old_pairs if str(d_p)[:10] < bd]
                mult_so_far = float(np.prod([m_p for _, m_p in kept])) if kept else 1.0
                kept.append((bd, float((1.0 + new_ret) / mult_so_far)))

                upd = dict(cur_hold)
                upd[ret_col] = new_ret
                upd[mtm_col] = kept
                upd["exit_date"] = bd
                upd["exit_hhmm"] = 925
                upd["exit_reason"] = "fangong_preempt"
                taken[-1] = upd
                swaps.append({"swap_date": bd, "by": pre_pool[0]["strategy"], "code6": pre_pool[0]["code6"], "ret_pct": round(new_ret * 100.0, 2)})
                cur_hold = None
                cur_ed, cur_eh = bd, 924

        elig = [
            c for c in cands
            if (not bool(c.get("is_untrig", False)))
            and ((not cur_ed) or (bd > cur_ed) or (bd == cur_ed and int(c.get("buy_hhmm", 925)) > cur_eh))
        ]
        if elig:
            elig.sort(key=_merged_sort_key)
            ch = dict(elig[0])
            cur_hold = ch
            taken.append(ch)
            cur_ed = str(ch["exit_date"])[:10]
            cur_eh = int(ch.get("exit_hhmm", 1500))

    tdf = pd.DataFrame(taken)
    # Build full MTM daily return array over eval_dts and verify exact tie-out!
    mult_all = np.ones(len(eval_dts), dtype=np.float64)
    for rec in taken:
        for dp, mv in (rec.get(mtm_col) or []):
            ti = d2i_e.get(str(dp)[:10])
            if ti is not None:
                mult_all[ti] *= float(mv)
    if taken:
        nav_mtm = float(np.prod(mult_all))
        nav_tr = float(np.prod(1.0 + tdf[ret_col].to_numpy(float)))
        assert abs(nav_mtm - nav_tr) / max(1.0, nav_tr) < 1e-6, f"Merged MTM tie-out diff: {nav_mtm} vs {nav_tr}"
        # Zero slot overlap assertion
        for i in range(1, len(taken)):
            p_ed = str(taken[i - 1]["exit_date"])[:10]
            p_eh = int(taken[i - 1].get("exit_hhmm", 1500))
            n_bd = str(taken[i]["buy_date"])[:10]
            n_bh = int(taken[i].get("buy_hhmm", 925))
            is_fg_p = (taken[i - 1].get("exit_reason") == "fangong_preempt")
            ok_ord = (n_bd > p_ed) or (n_bd == p_ed and (n_bh >= p_eh if is_fg_p else n_bh > p_eh))
            assert ok_ord, f"Overlap: {taken[i-1]['buy_date']}->{p_ed}@{p_eh} vs {n_bd}@{n_bh}"

    win_stats: dict[str, Any] = {}
    for wn, lo, hi in WINDOWS:
        win_stats[wn] = pe.summarize_strategy_window(
            tdf, tdf, None, eval_dts, bench_df, lo, hi, ret_col=ret_col, mtm_col=mtm_col
        )
        # Attach strategy mix inside window
        if not tdf.empty:
            tw = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
            win_stats[wn]["strat_counts"] = tw["strategy"].value_counts().to_dict() if not tw.empty else {}
        else:
            win_stats[wn]["strat_counts"] = {}

    return {"trades_df": tdf, "windows": win_stats, "swaps": swaps}


def build_track_b_daily_parity(
    panel: dict[str, Any],
    arrs: dict[str, np.ndarray],
    bench: dict[str, Any],
) -> dict[str, Any]:
    """
    Re-simulate exact production Track-B candidate pools (from rebuild_assets_full.pkl
    & step1_20cm_export.pkl) through the IDENTICAL Daily-Bar Execution Engine (2021-11-16..2026-11-16)
    so Era 1 / Era 2 Track A vs Track B vs 5m Prod is 100% apples-to-apples!
    """
    rb = pickle.loads(pe.REBUILD_FULL_PKL.read_bytes())
    vp30 = rb["vp_v232"]["pools_by_fee"]["030"]
    c6_tickers = panel["c6_tickers"]
    tk_ranges = panel["tk_ranges"]
    dt_v = arrs["dt"]

    s1_p = pe.REBUILD_FULL_PKL.parent / "step1_20cm_export.pkl"
    s1_20 = pickle.loads(s1_p.read_bytes()) if s1_p.exists() else {}

    def _find_tk_row(c6: str, bd: str) -> tuple[str, int] | None:
        for tk in c6_tickers.get(str(c6).zfill(6), []):
            s_r, e_r = tk_ranges[tk]
            dts_sub = dt_v[s_r:e_r]
            pos = int(np.searchsorted(dts_sub, bd))
            if pos < len(dts_sub) and str(dts_sub[pos]) == bd:
                return tk, s_r + pos
        return None

    def _convert_df(src_df: pd.DataFrame, st_override: str | None = None) -> pd.DataFrame:
        rows = []
        for r in src_df.to_dict("records"):
            bd = str(r["buy_date"])[:10]
            if bd < "2021-11-16" or bd > "2026-11-16":
                continue
            c6 = str(r.get("code6", r.get("c6", ""))).zfill(6)
            found = _find_tk_row(c6, bd)
            if found is None:
                continue
            tk, br = found
            st = st_override or str(r.get("strategy", ""))
            op_raw = float(arrs["open"][br])
            hi_raw = float(arrs["high"][br])
            pre_c = float(arrs["pre_c"][br])
            zt_px = float(arrs["zt_px"][br])
            op_pct = (op_raw / pre_c - 1.0) if (pre_c > 0 and op_raw > 0) else 0.0
            bh = int(r.get("buy_hhmm", 925))
            buy_px = op_raw
            if st == "3to4" and op_pct < 0.065:
                trig = min(zt_px, round(pre_c * 1.065, 2))
                buy_px = max(op_raw, min(hi_raw, trig)) if hi_raw >= trig else op_raw
            elif st == "high" and op_pct < 0.0:
                trig = min(zt_px, round(op_raw * 1.015, 2))
                buy_px = max(op_raw, min(hi_raw, trig)) if hi_raw >= trig else op_raw
            elif st == "1to2" and bh > 925:
                trig = min(zt_px, max(round(op_raw * 1.012, 2), round(pre_c * 1.065, 2)))
                buy_px = max(op_raw, min(hi_raw, trig)) if hi_raw >= trig else op_raw

            ex30 = pe.sim_chain_d2(arrs, tk_ranges, tk, br, buy_px, 0.0030)
            ex80 = pe.sim_chain_d2(arrs, tk_ranges, tk, br, buy_px, 0.0080)
            rows.append({
                "strategy": st, "buy_date": bd, "sig_date": "", "buy_hhmm": bh,
                "code6": c6, "c6": c6, "ticker": tk, "is_delisted": bool(arrs["is_delisted"][br]),
                "open_pct": op_pct, "is_untrig": False,
                "exit_date": ex30["exit_date"], "exit_hhmm": ex30["exit_hhmm"], "exit_reason": ex30["exit_reason"],
                "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
                "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
                "prod_5m_ret_030": float(r.get("net_ret", r.get("net_ret_030", np.nan))),
                "score": float(r.get("score", 80.0)), "tier": str(r.get("tier", st)),
            })
        return pd.DataFrame(rows)

    p6_all = pd.concat([vp30["pool6"], vp30["ep45"]], ignore_index=True)
    p6_all = p6_all[~p6_all["is_untrig"].fillna(False)].copy()
    tb_by_strat: dict[str, pd.DataFrame] = {}
    for st_k in ["high", "4to5", "3to4", "2to3", "1to2", "20cm"]:
        tb_by_strat[st_k] = _convert_df(p6_all[p6_all["strategy"] == st_k])
    if "Lite_Pure5F_Simple2" in s1_20:
        tb_by_strat["20cm_LitePure5F"] = _convert_df(s1_20["Lite_Pure5F_Simple2"]["pool"], st_override="20cm")

    # Fangong Track B Daily
    fg_rows = []
    for r in vp30["fangong"].to_dict("records"):
        bd = str(r["buy_date"])[:10]
        if bd < "2021-11-16" or bd > "2026-11-16":
            continue
        legs_raw = json.loads(r["legs_json"]) if isinstance(r.get("legs_json"), str) else []
        legs_in = []
        for lg in legs_raw:
            lg_c6 = str(lg.get("code6") or lg.get("c6") or lg.get("code") or "").zfill(6)
            f_tk = _find_tk_row(lg_c6, bd)
            if f_tk is not None:
                legs_in.append({"ticker": f_tk[0], "c6": lg_c6, "b_row": f_tk[1]})
        if not legs_in:
            continue
        ex30 = pe.sim_fangong_basket_daily(arrs, tk_ranges, legs_in, 0.0030)
        ex80 = pe.sim_fangong_basket_daily(arrs, tk_ranges, legs_in, 0.0080)
        fg_rows.append({
            "strategy": "jiushi", "buy_date": bd, "sig_date": str(r.get("t0_date", "")), "buy_hhmm": 925,
            "code6": "|".join(x["c6"] for x in legs_in), "c6": legs_in[0]["c6"],
            "ticker": "|".join(x["ticker"] for x in legs_in),
            "is_delisted": any(bool(arrs["is_delisted"][x["b_row"]]) for x in legs_in),
            "open_pct": 0.0, "is_untrig": False,
            "exit_date": ex30["exit_date"], "exit_hhmm": 1500, "exit_reason": "fangong_d5",
            "net_ret_030": ex30["net_ret"], "net_ret_080": ex80["net_ret"],
            "mtm_030": ex30["mtm_pairs"], "mtm_080": ex80["mtm_pairs"],
            "leg_details_030": ex30["leg_details"], "leg_details_080": ex80["leg_details"],
            "prod_5m_ret_030": float(r.get("net_ret", np.nan)),
            "score": float(r.get("score", 60.0)), "tier": "jiushi",
        })
    tb_by_strat["fangong"] = pd.DataFrame(fg_rows)

    # Also build 3to4_NoML & 2to3_OrigML Track B from step3 cache if present
    s3_p = pe.REBUILD_FULL_PKL.parent / "step3_2to3_3to4_results.pkl"
    if s3_p.exists():
        s3 = pickle.loads(s3_p.read_bytes())
        d34_node = (s3.get("3to4") or {}).get("3to4_NoML_Base90_44DOF")
        if d34_node and "pool_030" in d34_node:
            p34 = d34_node["pool_030"]
            if "is_untrig" in p34.columns:
                p34 = p34[~p34["is_untrig"].fillna(False)]
            tb_by_strat["3to4_NoML"] = _convert_df(p34, st_override="3to4")
        d23_node = (s3.get("2to3") or {}).get("2to3_V25_Orig_41DOF")
        if d23_node and "pool_030" in d23_node:
            p23 = d23_node["pool_030"]
            if "is_untrig" in p23.columns:
                p23 = p23[~p23["is_untrig"].fillna(False)]
            tb_by_strat["2to3_OrigML"] = _convert_df(p23, st_override="2to3")

    return tb_by_strat


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def _fmt_pct(v: float | None, mult: bool = False) -> str:
    if v is None:
        return "N/A"
    if mult:
        return f"{v:.2f}x ({(v - 1.0) * 100.0:+.1f}%)"
    return f"{v:+.2f}%"


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# 2016-2020 Backward Out-of-Sample Stress Test Report (Daily-Bar Parity Engine)")
    lines.append("")
    lines.append("> **Strict Experimental Discipline**:")
    lines.append("> - **Zero Lookahead & Zero Refitting**: Frozen `2021-2024` rules/weights (`frozen_20241231_ml.pkl`) applied raw to `2016-01-04 .. 2020-12-31`.")
    lines.append("> - **Zero Survivorship Bias**: Merged `a_daily.parquet` + `a_delisted_daily.parquet` + exact PIT `isST` & `float_mv_yi` (`a_valuation_isst_pit_2015_2026.parquet`).")
    lines.append("> - **Historical Limit Regimes**: CYB (`300xxx`) strictly `10%` before `2020-08-24` and `20%` on/after `2020-08-24`; KCB (`688xxx`) `20%` from `2019-07-29`; unbroken IPO yizi streaks excluded.")
    lines.append("> - **Apples-to-Apples Engine**: Identical Daily-Bar Execution Engine across Era 0 (`16-20`), Era 1 (`21-24`), and Era 2 (`25-26`) (`30bps` and `80bps+swap30`).")
    lines.append("")

    # 1. Benchmarks & Delisted Audit
    b_w = summary["benchmarks"]
    lines.append("## 1. Historical Regime Context & Survivorship Audit")
    lines.append("")
    lines.append("| Window | CSI 300 Total | EW All-A Total | T0_TAPE Triggers | Active Universe Delisted Triggers (`16-20` Pool) |")
    lines.append("|---|---:|---:|---:|---|")
    for wn in ["Era0_16_20", "Y2016", "Y2017", "Y2018", "Y2019", "Y2020", "Era1_21_24", "Era2_25_26"]:
        bw = b_w[wn]
        lines.append(
            f"| {wn} | {(bw['csi300_mult']-1)*100:+.1f}% | {(bw['ew_mult']-1)*100:+.1f}% | {bw['t0_tape_cnt']} | {summary['delisted_audit'].get(wn, '-')} |"
        )
    lines.append("")

    # 2. Feature Coverage Audit Table
    lines.append("## 2. Pre-2021 Feature Coverage Audit (No Backfilling / Neutral `0` Missing)")
    lines.append("")
    lines.append("| Strategy | `16-01..18-04` (Pre-KPL) | `18-04..20-12` (Post-KPL) | `21-26` | Unobservable Pre-2021 Features (Set Neutral `0` / `NaN`) |")
    lines.append("|---|---:|---:|---:|---|")
    for r in summary["feature_coverage"]:
        lines.append(
            f"| {r['strategy']} | {r['obs_16_18Q1']}/{r['total_items']} ({r['pct_16_18Q1']:.1f}%) | "
            f"{r['obs_18Q2_20']}/{r['total_items']} ({r['pct_18Q2_20']:.1f}%) | "
            f"{r['obs_21_26']}/{r['total_items']} ({r['pct_21_26']:.1f}%) | {r['missing_pre21']} |"
        )
    lines.append("")

    # 3. 3-Era Apples-to-Apples Standalone Table (Track A vs Track B)
    lines.append("## 3. 3-Era Apples-to-Apples Strategy Matrix (30bps Single-Slot & Daily-EW)")
    lines.append("")
    lines.append("| Strategy (Track A Daily) | Era 0 (`16-20`) N | Era 0 Slot Mult | Era 0 WR% / PLR | Era 0 Ex3% | Era 0 SelAlpha | Era 0 Excess CSI300 | Era 1 (`21-24`) Slot | Era 2 (`25-26`) Slot |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    st_order = [
        "high", "high_USVeto", "4to5", "3to4_NoML", "3to4_WithML",
        "2to3_OrigML", "2to3_NoML", "1to2_FrozenProd", "1to2_QuantDiag",
        "20cm_LitePure5F_Strict4", "20cm_LitePure4F_NoSeal", "20cm_V231_Base", "20cm_OrigML",
        "fangong_Frozen20cm", "fangong_10cm_Diag",
        "5board_SZ", "5board_All10", "5board_All10_ChainD2",
    ]
    sa = summary["standalone_track_a_030"]
    for sk in st_order:
        if sk not in sa:
            continue
        e0 = sa[sk]["Era0_16_20"]
        e1 = sa[sk]["Era1_21_24"]
        e2 = sa[sk]["Era2_25_26"]
        lines.append(
            f"| {sk} | {e0['n_slot']} (pool {e0['n_pool']}, dl {e0['n_delisted_pool']}) | "
            f"{e0['slot_comp_mult']:.2f}x | "
            f"{e0['slot_wr_pct'] or 0:.1f}% / {e0['slot_plr'] or 0:.2f} | "
            f"{_fmt_pct(e0['slot_ex3_pct'])} | "
            f"{_fmt_pct(e0['sel_alpha_chain_pp'])} | "
            f"{e0['slot_excess_csi300_pp']:+.1f}pp | "
            f"{e1['slot_comp_mult']:.2f}x (n={e1['n_slot']}) | "
            f"{e2['slot_comp_mult']:.2f}x (n={e2['n_slot']}) |"
        )
    lines.append("")

    # Track A vs Track B Parity check on Era 1 V25Win & Era 2
    lines.append("### Track A vs Track B (`Prod_DailyEngine`) vs `Prod 5m` Parity Check (`2021-11-16..2026-11-16`)")
    lines.append("")
    lines.append("| Strategy | Track A (`Pre21 Features, Daily`) `21-24` / `25-26` | Track B (`Full Prod Signals, Daily`) `21-24` / `25-26` | Prod `5m` Mean Ret (N) |")
    lines.append("|---|---|---|---|")
    tb = summary.get("standalone_track_b_030", {})
    for a_k, b_k in [
        ("high", "high"), ("4to5", "4to5"), ("3to4_NoML", "3to4_NoML"),
        ("2to3_OrigML", "2to3_OrigML"), ("1to2_FrozenProd", "1to2"),
        ("20cm_LitePure5F_Strict4", "20cm_LitePure5F"), ("fangong_Frozen20cm", "fangong"),
    ]:
        if a_k in sa and b_k in tb:
            a1, a2 = sa[a_k]["Era1_V25Win"], sa[a_k]["Era2_25_26"]
            b1, b2 = tb[b_k]["Era1_V25Win"], tb[b_k]["Era2_25_26"]
            p5_m = tb[b_k].get("prod_5m_mean_pct")
            lines.append(
                f"| {a_k} | {a1['slot_comp_mult']:.2f}x (n={a1['n_slot']}) / {a2['slot_comp_mult']:.2f}x (n={a2['n_slot']}) | "
                f"{b1['slot_comp_mult']:.2f}x (n={b1['n_slot']}) / {b2['slot_comp_mult']:.2f}x (n={b2['n_slot']}) | "
                f"{_fmt_pct(p5_m)} |"
            )
    lines.append("")

    # 4. Raw Board Pools in 2016-2020
    lines.append("## 4. Raw Unfiltered Board Pool Baseline (Daily-EW, 30bps): Did the Underlying Pond Even Work in `16-20`?")
    lines.append("")
    lines.append("| Raw Pool | `16-20` Days / Trades | `16-20` Daily-EW Comp | `16-20` Mean Trade% | `21-24` Daily-EW Comp | `25-26` Daily-EW Comp |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for rk, rw in summary["raw_pools_030"].items():
        r0, r1, r2 = rw["Era0_16_20"], rw["Era1_21_24"], rw["Era2_25_26"]
        lines.append(
            f"| {rk} | {r0['n_days_ew']}d / {r0['n_pool']} | {r0['ew_comp_mult']:.2f}x | {_fmt_pct(r0['slot_mean_pct'])} | "
            f"{r1['ew_comp_mult']:.2f}x (n={r1['n_pool']}) | {r2['ew_comp_mult']:.2f}x (n={r2['n_pool']}) |"
        )
    lines.append("")

    # 5. Merged V25.0 Portfolio Comparison
    lines.append("## 5. Merged Single-Slot Portfolio Stress Test (`30bps` & `80bps+swap30`)")
    lines.append("")
    lines.append("| Merged Portfolio | Era 0 (`16-20`) `30bps` (N, WR, MDD, CSI300 Ex) | Era 0 `80bps+swap30` | Era 1 (`21-24`) `30bps` | Era 2 (`25-26`) `30bps` |")
    lines.append("|---|---|---|---|---|")
    mg30 = summary["merged_030"]
    mg80 = summary["merged_080"]
    for mk in mg30:
        w0 = mg30[mk]["Era0_16_20"]
        w0_8 = mg80[mk]["Era0_16_20"]
        w1 = mg30[mk]["Era1_21_24"]
        w2 = mg30[mk]["Era2_25_26"]
        lines.append(
            f"| {mk} | {w0['slot_comp_mult']:.2f}x (n={w0['n_slot']}, WR={w0['slot_wr_pct'] or 0:.1f}%, MDD={w0['slot_mdd_pct']:.1f}%, Ex={w0['slot_excess_csi300_pp']:+.1f}pp) | "
            f"{w0_8['slot_comp_mult']:.2f}x (Ex={w0_8['slot_excess_csi300_pp']:+.1f}pp) | "
            f"{w1['slot_comp_mult']:.2f}x (n={w1['n_slot']}, MDD={w1['slot_mdd_pct']:.1f}%) | "
            f"{w2['slot_comp_mult']:.2f}x (n={w2['n_slot']}, MDD={w2['slot_mdd_pct']:.1f}%) |"
        )
    lines.append("")

    # 6. Yearly Breakdown 2016..2020 for Key Strategies & Merged Portfolios
    lines.append("## 6. Year-by-Year `2016..2020` Breakdown (30bps, Single-Slot + CSI 300 Excess)")
    lines.append("")
    lines.append("| Variant | 2016 | 2017 | 2018 | 2019 | 2020 |")
    lines.append("|---|---|---|---|---|---|")
    yrs = ["Y2016", "Y2017", "Y2018", "Y2019", "Y2020"]
    lines.append(
        "| *CSI 300 Benchmark* | "
        + " | ".join(f"{(b_w[y]['csi300_mult']-1)*100:+.1f}%" for y in yrs)
        + " |"
    )
    lines.append(
        "| *EW All-A Benchmark* | "
        + " | ".join(f"{(b_w[y]['ew_mult']-1)*100:+.1f}%" for y in yrs)
        + " |"
    )
    for mk in ["M3_PostSurgery_Strict", "M3_Lite4FNoSeal", "M3_With_Tier0_5Board_SZ", "M_AllNoML", "M_PreSurgery_WithML"]:
        if mk in mg30:
            cells = []
            for y in yrs:
                w = mg30[mk][y]
                cells.append(f"{w['slot_comp_mult']:.2f}x (n={w['n_slot']}, Ex={w['slot_excess_csi300_pp']:+.0f}pp)")
            lines.append(f"| **{mk}** | " + " | ".join(cells) + " |")
    for sk in ["high", "4to5", "3to4_NoML", "3to4_WithML", "2to3_OrigML", "2to3_NoML", "1to2_FrozenProd", "20cm_LitePure4F_NoSeal", "5board_SZ", "5board_All10", "fangong_10cm_Diag"]:
        if sk in sa:
            cells = []
            for y in yrs:
                w = sa[sk][y]
                cells.append(f"{w['slot_comp_mult']:.2f}x (n={w['n_slot']})")
            lines.append(f"| {sk} | " + " | ".join(cells) + " |")
    lines.append("")

    # 7. Hypothesis & ML-Overlay Survival Verdicts
    lines.append("## 7. Hypothesis & ML-Overlay Survival Verdicts (`2016–2020`)")
    lines.append("")
    # Auto-generate factual comparison lines from summary metrics
    e0_23ml = sa["2to3_OrigML"]["Era0_16_20"]
    e0_23no = sa["2to3_NoML"]["Era0_16_20"]
    e0_34no = sa["3to4_NoML"]["Era0_16_20"]
    e0_34ml = sa["3to4_WithML"]["Era0_16_20"]
    e0_20l5 = sa["20cm_LitePure5F_Strict4"]["Era0_16_20"]
    e0_20l4 = sa["20cm_LitePure4F_NoSeal"]["Era0_16_20"]
    e0_20v2 = sa["20cm_V231_Base"]["Era0_16_20"]
    e0_20ml = sa["20cm_OrigML"]["Era0_16_20"]
    e0_5bsz = sa["5board_SZ"]["Era0_16_20"]
    e0_5ball = sa["5board_All10"]["Era0_16_20"]

    lines.append(
        f"1. **`2to3` ML Overlay (`m2_pair_cold45_d15`)**: `2to3_OrigML` = {e0_23ml['slot_comp_mult']:.2f}x "
        f"(n={e0_23ml['n_slot']}, WR={e0_23ml['slot_wr_pct'] or 0:.1f}%, Ex3={_fmt_pct(e0_23ml['slot_ex3_pct'])}) vs "
        f"`2to3_NoML` = {e0_23no['slot_comp_mult']:.2f}x (n={e0_23no['n_slot']}, WR={e0_23no['slot_wr_pct'] or 0:.1f}%, Ex3={_fmt_pct(e0_23no['slot_ex3_pct'])})."
    )
    lines.append(
        f"2. **`3to4` ML Strip (`NoML` vs `WithML m4_4way_bl15`)**: `3to4_NoML` = {e0_34no['slot_comp_mult']:.2f}x "
        f"(n={e0_34no['n_slot']}, WR={e0_34no['slot_wr_pct'] or 0:.1f}%) vs "
        f"`3to4_WithML` = {e0_34ml['slot_comp_mult']:.2f}x (n={e0_34ml['n_slot']}, WR={e0_34ml['slot_wr_pct'] or 0:.1f}%)."
    )
    lines.append(
        f"3. **`20cm` (`2019-07..2020-12`) Surgery Survival**: `LitePure5F_Strict4` = {e0_20l5['slot_comp_mult']:.2f}x (n={e0_20l5['n_slot']}), "
        f"`LitePure4F_NoSeal` = {e0_20l4['slot_comp_mult']:.2f}x (n={e0_20l4['n_slot']}), "
        f"`V231_Base` = {e0_20v2['slot_comp_mult']:.2f}x (n={e0_20v2['n_slot']}), "
        f"`OrigML` = {e0_20ml['slot_comp_mult']:.2f}x (n={e0_20ml['n_slot']})."
    )
    lines.append(
        f"4. **Tier-0 `独立五板` (`2016–2020`)**: `5board_SZ` = {e0_5bsz['slot_comp_mult']:.2f}x "
        f"(n={e0_5bsz['n_slot']}, WR={e0_5bsz['slot_wr_pct'] or 0:.1f}%, PLR={e0_5bsz['slot_plr'] or 0:.2f}, MDD={e0_5bsz['slot_mdd_pct']:.1f}%), "
        f"`5board_All10` = {e0_5ball['slot_comp_mult']:.2f}x (n={e0_5ball['n_slot']}, WR={e0_5ball['slot_wr_pct'] or 0:.1f}%, MDD={e0_5ball['slot_mdd_pct']:.1f}%)."
    )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t_start = time.time()
    print("[Backtest 2016-2020] Starting 100% survivorship-free Daily-Bar Parity audit...", flush=True)

    panel = pe.load_historical_panel()
    bench = pe.build_benchmarks_and_macro(panel)
    mkt_stats = pe.build_daily_market_stats(panel, bench)
    anc = pe.load_ancillary_pit_sources(panel)
    kpl = pe.build_kpl_8y_metadata(panel)
    frozen_ml = pickle.loads(pe.FROZEN_ML_PKL.read_bytes())

    ta = sm.extract_and_score_track_a(panel, bench, mkt_stats, anc, kpl, frozen_ml)
    pools_a = ta["pools"]
    raw_a = ta["raw_pools"]
    arrs = ta["arrs"]
    tk_ranges = panel["tk_ranges"]
    bench_df = bench["bench_df"]
    eval_dts = [d for d in panel["eval_dts"] if "2016-01-04" <= d <= "2026-11-26"]

    # Map each strategy to its raw same-board baseline
    raw_map = {
        "high": "Raw_high",
        "high_USVeto": "Raw_high",
        "4to5": "Raw_4to5",
        "3to4_NoML": "Raw_3to4",
        "3to4_WithML": "Raw_3to4",
        "2to3_OrigML": "Raw_2to3",
        "2to3_NoML": "Raw_2to3",
        "1to2_FrozenProd": "Raw_1to2",
        "1to2_QuantDiag": "Raw_1to2",
        "20cm_LitePure5F_Strict4": "Raw_20cm",
        "20cm_LitePure4F_NoSeal": "Raw_20cm",
        "20cm_V231_Base": "Raw_20cm",
        "20cm_OrigML": "Raw_20cm",
        "fangong_Frozen20cm": "Raw_fangong20",
        "fangong_10cm_Diag": "Raw_fangong10",
        "5board_SZ": "Raw_5board",
        "5board_All10": "Raw_5board",
        "5board_All10_ChainD2": "Raw_5board",
    }

    standalone_030: dict[str, dict[str, Any]] = {}
    standalone_080: dict[str, dict[str, Any]] = {}
    for sk, pdf in pools_a.items():
        rw_df = raw_a.get(raw_map.get(sk, ""))
        sl_df = pe.select_standalone_slot(pdf, "score") if not pdf.empty else pd.DataFrame()
        standalone_030[sk] = {}
        standalone_080[sk] = {}
        for wn, lo, hi in WINDOWS:
            standalone_030[sk][wn] = pe.summarize_strategy_window(
                sl_df, pdf, rw_df, eval_dts, bench_df, lo, hi, ret_col="net_ret_030", mtm_col="mtm_030"
            )
            standalone_080[sk][wn] = pe.summarize_strategy_window(
                sl_df, pdf, rw_df, eval_dts, bench_df, lo, hi, ret_col="net_ret_080", mtm_col="mtm_080"
            )

    raw_pools_030: dict[str, dict[str, Any]] = {}
    for rk, rdf in raw_a.items():
        raw_pools_030[rk] = {}
        sl_r = pe.select_standalone_slot(rdf, "score") if not rdf.empty else pd.DataFrame()
        for wn, lo, hi in WINDOWS:
            raw_pools_030[rk][wn] = pe.summarize_strategy_window(
                sl_r, rdf, None, eval_dts, bench_df, lo, hi, ret_col="net_ret_030", mtm_col="mtm_030"
            )

    # Track B (Prod_DailyEngine over 2021-11-16..2026-11-16)
    print("[Backtest 2016-2020] Running Track B (Prod_DailyEngine parity 2021-11-16..2026-11-16)...", flush=True)
    tb_strats = build_track_b_daily_parity(panel, arrs, bench)
    standalone_tb_030: dict[str, Any] = {}
    for bk, bdf in tb_strats.items():
        sl_b = pe.select_standalone_slot(bdf, "score") if not bdf.empty else pd.DataFrame()
        res_b: dict[str, Any] = {}
        for wn, lo, hi in WINDOWS:
            res_b[wn] = pe.summarize_strategy_window(
                sl_b, bdf, None, eval_dts, bench_df, lo, hi, ret_col="net_ret_030", mtm_col="mtm_030"
            )
        if not sl_b.empty and "prod_5m_ret_030" in sl_b.columns:
            p5 = sl_b["prod_5m_ret_030"].dropna().to_numpy(float)
            res_b["prod_5m_mean_pct"] = round(float(p5.mean() * 100.0), 2) if len(p5) else None
        standalone_tb_030[bk] = res_b

    # Merged Portfolios (Track A across 2016..2026, 30bps & 80bps+swap30)
    print("[Backtest 2016-2020] Running Merged Single-Slot Portfolios (30bps & 80bps+swap30)...", flush=True)
    merged_specs = {
        "M3_PostSurgery_Strict": ["high", "4to5", "3to4_NoML", "2to3_OrigML", "1to2_FrozenProd", "20cm_LitePure5F_Strict4", "fangong_Frozen20cm"],
        "M3_Lite4FNoSeal": ["high", "4to5", "3to4_NoML", "2to3_OrigML", "1to2_FrozenProd", "20cm_LitePure4F_NoSeal", "fangong_Frozen20cm"],
        "M3_With_Tier0_5Board_SZ": ["5board_SZ", "high", "4to5", "3to4_NoML", "2to3_OrigML", "1to2_FrozenProd", "20cm_LitePure5F_Strict4", "fangong_Frozen20cm"],
        "M3_With_Tier0_5Board_All10": ["5board_All10", "high", "4to5", "3to4_NoML", "2to3_OrigML", "1to2_FrozenProd", "20cm_LitePure5F_Strict4", "fangong_Frozen20cm"],
        "M_AllNoML": ["high", "4to5", "3to4_NoML", "2to3_NoML", "1to2_FrozenProd", "20cm_LitePure4F_NoSeal", "fangong_Frozen20cm"],
        "M_PreSurgery_WithML": ["high", "4to5", "3to4_WithML", "2to3_OrigML", "1to2_FrozenProd", "20cm_OrigML", "fangong_Frozen20cm"],
        "M_No20cm_Stopped": ["high", "4to5", "3to4_NoML", "2to3_OrigML", "1to2_FrozenProd", "fangong_Frozen20cm"],
    }
    merged_030: dict[str, Any] = {}
    merged_080: dict[str, Any] = {}
    for mk, s_list in merged_specs.items():
        dfs_m = [pools_a[s] for s in s_list]
        r30 = sim_merged_portfolio_daily(dfs_m, eval_dts, bench_df, arrs, tk_ranges, fee_bps=30.0, swap_bps=0.0, ret_col="net_ret_030", mtm_col="mtm_030", leg_col="leg_details_030")
        r80 = sim_merged_portfolio_daily(dfs_m, eval_dts, bench_df, arrs, tk_ranges, fee_bps=80.0, swap_bps=30.0, ret_col="net_ret_080", mtm_col="mtm_080", leg_col="leg_details_080")
        merged_030[mk] = r30["windows"]
        merged_080[mk] = r80["windows"]

    # Track B Merged (2021-11-16..2026-11-16)
    tb_m3 = sim_merged_portfolio_daily(
        [tb_strats[k] for k in ["high", "4to5", "3to4_NoML", "2to3_OrigML", "1to2", "20cm_LitePure5F", "fangong"] if k in tb_strats],
        eval_dts, bench_df, arrs, tk_ranges, fee_bps=30.0, swap_bps=0.0,
    )

    # Benchmarks + Delisted audit
    benchmarks_out: dict[str, Any] = {}
    delisted_audit: dict[str, str] = {}
    all_pools_16_20 = pd.concat([d for k, d in pools_a.items() if d is not None and not d.empty], ignore_index=True)
    for wn, lo, hi in WINDOWS:
        wdts = [d for d in eval_dts if lo <= d <= hi]
        c3 = float(np.prod(1.0 + bench_df["csi300_ret"].reindex(wdts).fillna(0.0).to_numpy(float)))
        ew = float(np.prod(1.0 + bench_df["ew_ret"].reindex(wdts).fillna(0.0).to_numpy(float)))
        t0c = int(mkt_stats.loc[wdts, "t0_tape_triggered"].sum()) if wdts else 0
        benchmarks_out[wn] = {"csi300_mult": round(c3, 4), "ew_mult": round(ew, 4), "t0_tape_cnt": t0c, "n_days": len(wdts)}
        sub_p = all_pools_16_20[(all_pools_16_20["buy_date"] >= lo) & (all_pools_16_20["buy_date"] <= hi)]
        dl_rows = sub_p[sub_p["is_delisted"]] if not sub_p.empty else pd.DataFrame()
        delisted_audit[wn] = f"{len(dl_rows)} hits ({dl_rows['ticker'].nunique() if not dl_rows.empty else 0} tickers)"

    # Hard verification assertions
    assert "yfinance" not in sys.modules, "D12 violation: yfinance imported!"
    dl_16_20 = all_pools_16_20[(all_pools_16_20["buy_date"] <= "2020-12-31") & (all_pools_16_20["is_delisted"])]
    assert len(dl_16_20) > 0, "Expected non-zero delisted stock signals in 2016-2020!"

    summary = _sanitize_json({
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_sec": round(time.time() - t_start, 2),
            "era0": "2016-01-04..2020-12-31",
            "era1": "2021-01-04..2024-12-31",
            "era2": "2025-01-02..2026-11-26",
            "zero_refitting": True,
            "zero_yfinance": True,
            "delisted_tickers_total": len(panel["dl_tickers"]),
            "delisted_hits_16_20": int(len(dl_16_20)),
            "delisted_unique_16_20": int(dl_16_20["ticker"].nunique()),
        },
        "benchmarks": benchmarks_out,
        "delisted_audit": delisted_audit,
        "feature_coverage": ta["feature_coverage_audit"],
        "standalone_track_a_030": standalone_030,
        "standalone_track_a_080": standalone_080,
        "standalone_track_b_030": standalone_tb_030,
        "raw_pools_030": raw_pools_030,
        "merged_030": merged_030,
        "merged_080": merged_080,
        "track_b_merged_030": tb_m3["windows"],
    })

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(summary, OUT_DIR / "BACKWARD_OOS_2016_2020_REPORT.md")
    print(f"[DONE] Saved summary.json & BACKWARD_OOS_2016_2020_REPORT.md in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
