#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_v22_fangong_bridge.py
A股《反攻》策略 Wave 2 / Wave 3 通用工程桥接库：
  1. 审计 V22.0 277 笔基线在 17 轮（T0_TAPE）与 22 轮（Trig_Union）窗口的真实占用与抢占空闲窗口。
  2. 支持 8+ 种退出规则（H1_CLOSE / H2_CLOSE / H3_CLOSE / H5_CLOSE / TRAIL6 / TRAIL8 / H5_TRAIL6 / H5_TRAIL6_EXT58 / MA5_CLOSE），
     严守零未来函数与 _cache_nofin_full 精确可卖性顺延。
  3. 暴露标准评估接口 evaluate_scorecard_in_v22(...)，严密区分 top_k=1 单仓与 top_k=3 等权分仓口径，
     同步产出独立绩效 + V22.0 单仓抢占合并绩效 + 逐笔对照 4x IM 期货 + 50bps/80bps 滑点压测。

硬红线：
- 永久禁止 import yfinance；所有上游数据只读；SQLite（如使用）必须 mode=ro。
- 绝对不修改任何上游生产文件。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import math
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance is permanently forbidden"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
ROOT = SIM.parent
JIUSHI_DIR = SIM / "backtests_astock/v22_jiushi_short_20261201"
P3_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
CDIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"

for _p in (str(HERE), str(JIUSHI_DIR), str(P3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _jiushi_lib as jl  # noqa: E402
import _v22_engine as v22  # noqa: E402
import _small_sample_audit as ssa  # noqa: E402

EXPECTED_TAPE17: list[str] = [
    "2022-03-16", "2022-04-27", "2022-10-12", "2022-11-01", "2022-11-29",
    "2023-07-25", "2023-12-28", "2024-02-08", "2024-02-29", "2024-04-17",
    "2024-07-31", "2024-09-24", "2024-10-14", "2024-11-05", "2025-01-14",
    "2026-04-08", "2026-11-04",
]

EXPECTED_UNION22: list[str] = [
    "2022-03-16", "2022-04-26", "2022-10-14", "2023-08-29", "2023-11-03",
    "2023-12-28", "2024-02-01", "2024-02-29", "2024-06-24", "2024-07-31",
    "2024-09-24", "2024-10-18", "2024-11-05", "2025-01-14", "2025-02-06",
    "2025-04-09", "2025-09-05", "2026-04-08", "2026-06-15", "2026-07-21",
    "2026-08-04", "2026-11-04",
]

LIVE_HOLDOUT_DATE = "2026-11-27"

CANONICAL_EXIT_MODES: tuple[str, ...] = (
    "H1_CLOSE",
    "H2_CLOSE",
    "H3_CLOSE",
    "H5_CLOSE",
    "TRAIL6",
    "TRAIL8",
    "H5_TRAIL6",
    "MA5_CLOSE",
)

EXIT_MODE_ALIASES: dict[str, str] = {
    "H1": "H1_CLOSE",
    "H1_CLOSE": "H1_CLOSE",
    "RET_H1": "H1_CLOSE",
    "H2": "H2_CLOSE",
    "H2_CLOSE": "H2_CLOSE",
    "RET_H2": "H2_CLOSE",
    "H3": "H3_CLOSE",
    "H3_CLOSE": "H3_CLOSE",
    "RET_H3": "H3_CLOSE",
    "H5": "H5_CLOSE",
    "H5_CLOSE": "H5_CLOSE",
    "RET_H5": "H5_CLOSE",
    "TRAIL6": "TRAIL6",
    "TRAIL6_CLOSE": "TRAIL6",
    "RET_TRAIL6": "TRAIL6",
    "TRAIL8": "TRAIL8",
    "TRAIL8_CLOSE": "TRAIL8",
    "H5_TRAIL6": "H5_TRAIL6",
    "H5+TRAIL6": "H5_TRAIL6",
    "H5_TRAIL6_CAP5": "H5_TRAIL6",
    "H5_TRAIL6_EXT58": "H5_TRAIL6_EXT58",
    "H5_EXT_TRAIL6": "H5_TRAIL6_EXT58",
    "MA5": "MA5_CLOSE",
    "MA5_CLOSE": "MA5_CLOSE",
    "破MA5": "MA5_CLOSE",
    "破 MA5": "MA5_CLOSE",
}

_BRIDGE_CTX: Optional[dict[str, Any]] = None


def normalize_exit_mode(exit_mode: str) -> str:
    key = str(exit_mode).strip().upper()
    if key in EXIT_MODE_ALIASES:
        return EXIT_MODE_ALIASES[key]
    raw_strip = str(exit_mode).strip()
    if raw_strip in EXIT_MODE_ALIASES:
        return EXIT_MODE_ALIASES[raw_strip]
    raise ValueError(f"Unsupported exit_mode '{exit_mode}'. Supported: {CANONICAL_EXIT_MODES} (+ 'H5_TRAIL6_EXT58')")


def resolve_trigger_dates(trigger_set: str | Iterable[str], cal_5y: list[str]) -> tuple[str, list[str]]:
    if isinstance(trigger_set, str):
        key = trigger_set.strip().upper()
        if key in ("T0_TAPE", "TAPE17", "17"):
            return "T0_TAPE", list(EXPECTED_TAPE17)
        if key in ("TRIG_UNION", "UNION22", "22"):
            return "Trig_Union", list(EXPECTED_UNION22)
        raise ValueError(f"Unknown trigger_set '{trigger_set}'; expected 'T0_TAPE' or 'Trig_Union'")
    cal_valid = set(cal_5y[:-1])
    dts = sorted(str(d)[:10] for d in trigger_set if str(d)[:10] != LIVE_HOLDOUT_DATE and str(d)[:10] in cal_valid)
    return "CUSTOM", dts


def _build_v22_day_state(assets: dict, by_dt_b: dict, by_dt_e: dict) -> dict[str, dict[str, Any]]:
    """Replay exact V22.0 7-strategy single-slot timeline to capture day-by-day entering/new-entry/preempt state."""
    cal_5y = assets["c_v22"]["cal_5y"]
    state_on_day: dict[str, dict[str, Any]] = {}
    cur_hold: Optional[dict[str, Any]] = None
    cur_ed, cur_eh = "", 0

    for dt in cal_5y:
        entering_hold = dict(cur_hold) if cur_hold is not None else None
        entering_ed, entering_eh = cur_ed, cur_eh
        grp_b = by_dt_b.get(dt, [])
        grp_e = by_dt_e.get(dt, [])

        picked = None
        picked_kind = None
        for r in grp_b:
            if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                picked = r
                picked_kind = "V22_UNTRIG_LOCK_T1" if bool(r.is_untrig) else "V22_NEW_ENTRY_T1"
                if bool(r.is_untrig):
                    cur_hold = {
                        "strategy": str(r.strategy),
                        "tier": str(r.tier),
                        "code": str(r.code).zfill(6),
                        "name": str(r.name),
                        "buy_date": str(r.buy_date),
                        "buy_hhmm": int(r.buy_hhmm),
                        "exit_date": str(r.exit_date),
                        "exit_hhmm": int(r.exit_hhmm),
                        "net_ret": float(r.net_ret),
                        "is_untrig": True,
                    }
                else:
                    cur_hold = r._asdict()
                    cur_hold["code"] = str(cur_hold["code"]).zfill(6)
                    cur_hold["is_untrig"] = False
                cur_ed, cur_eh = str(r.exit_date), int(r.exit_hhmm)
                break

        if picked is None:
            for r in grp_e:
                if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                    picked = r
                    picked_kind = "V22_NEW_ENTRY_T1"
                    cur_hold = r._asdict()
                    cur_hold["code"] = str(cur_hold["code"]).zfill(6)
                    cur_hold["is_untrig"] = False
                    cur_ed, cur_eh = str(r.exit_date), int(r.exit_hhmm)
                    break

        preempt_cand = None
        if grp_b:
            r0 = grp_b[0]
            if (not bool(r0.is_untrig)) or (str(r0.tier) in {"3to4_S(>=102)", "high_S(>=96)"}):
                preempt_cand = r0
        elif grp_e:
            preempt_cand = grp_e[0]

        state_on_day[dt] = {
            "entering_hold": entering_hold,
            "entering_ed": entering_ed,
            "entering_eh": entering_eh,
            "picked": picked,
            "picked_kind": picked_kind,
            "preempt_cand": preempt_cand,
        }
    return state_on_day


def load_bridge_context(force_reload: bool = False) -> dict[str, Any]:
    """Load and cache all V22.0 + _cache_nofin_full arrays, pools, and 277-trade baselines."""
    global _BRIDGE_CTX
    if _BRIDGE_CTX is not None and not force_reload:
        return _BRIDGE_CTX

    assets = jl.load_all_assets()
    trigs = jl.get_triggers(assets)
    assert trigs["Trig_Union"] == EXPECTED_UNION22, "Trig_Union mismatch with _jiushi_lib"

    c_v22 = assets["c_v22"]
    cal_5y = c_v22["cal_5y"]
    cal_idx = {d: i for i, d in enumerate(cal_5y)}

    dates = np.load(CDIR / "dates.npy", allow_pickle=True).astype(str)
    tickers = np.load(CDIR / "tickers.npy", allow_pickle=True).astype(str)
    codes = np.array([str(c).zfill(6) for c in np.load(CDIR / "codes.npy", allow_pickle=True)])
    T, N = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}

    ht = np.load(CDIR / "has_trade.npy")
    trad = np.load(CDIR / "tradable_T.npy")
    isst = np.load(CDIR / "is_st.npy")
    dl = np.load(CDIR / "days_listed.npy")
    ao = np.load(CDIR / "adj_open.npy")
    ah = np.load(CDIR / "adj_high.npy")
    al = np.load(CDIR / "adj_low.npy")
    ac = np.load(CDIR / "adj_close.npy")
    pac = np.load(CDIR / "prev_adj_close.npy")
    r1 = np.load(CDIR / "r1.npy")
    amty = np.load(CDIR / "amount_yuan.npy")

    ac_ff = pd.DataFrame(np.where(ht & (ac > 0), ac, np.nan)).ffill().to_numpy(np.float32)
    ma5 = pd.DataFrame(ac_ff).rolling(5, min_periods=3).mean().to_numpy(np.float32)

    is_bj_stk = np.array([t.endswith(".BJ") for t in tickers], dtype=bool)
    is_kcb_stk = np.array([t[:3] in ("688", "689") for t in tickers], dtype=bool)
    is_cyb_stk = np.array([t[:3] in ("300", "301", "302") for t in tickers], dtype=bool)
    board_mat = np.zeros((T, N), dtype=np.int8)
    board_mat[int(np.searchsorted(dates, "2019-07-22", side="left")):, is_kcb_stk] = 1
    board_mat[int(np.searchsorted(dates, "2020-08-24", side="left")):, is_cyb_stk] = 1
    board_mat[int(np.searchsorted(dates, "2021-11-15", side="left")):, is_bj_stk] = 2

    lim_mat = np.full((T, N), 0.10, dtype=np.float32)
    lim_mat[board_mat == 1] = 0.20
    lim_mat[board_mat == 2] = 0.30
    lim_mat[isst & (board_mat == 0)] = 0.05

    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    dt_exact = ht & (r1 <= (-lim_mat + 0.003)) & np.isfinite(r1)
    one_zt = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret >= (lim_mat - 0.003))
    one_dt = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret <= (-lim_mat + 0.003))

    sellable_close = trad & ht & (~one_dt) & (~dt_exact) & np.isfinite(ac) & (ac > 0)
    sellable_open = trad & ht & (~one_dt) & (op_ret > (-lim_mat + 0.003)) & np.isfinite(ao) & (ao > 0)
    buyable_open_core = (
        trad & ht & (~isst) & (~one_zt) & np.isfinite(op_ret)
        & (op_ret < (lim_mat - 0.003)) & np.isfinite(ao) & (ao > 0) & (amty > 0)
    )

    pool_cache: dict[str, dict[str, Any]] = {}
    base_sims: dict[str, dict[str, Any]] = {}
    base_evs: dict[str, dict[str, Any]] = {}
    champ = assets["champ"]

    for fm in ("030", "050", "080"):
        pool6, ut_df = v22.eng.build_bundle_pools(c_v22, v22.CFG_V21, fee_mode=fm)
        ep45 = v22.prepare_4to5_pool(assets["raw45"], "Pos5", fm, cal_5y, "4to5_SJ114_7f_DtDefer")
        base_df = pd.concat([pool6, ut_df], ignore_index=True) if not ut_df.empty else pool6.copy()
        base_df["prio"] = base_df["tier"].map(v22.eng.m1.S2C_MAP).fillna(999).astype(float)
        base_df = base_df[base_df["prio"] < 999].copy()
        is_s_cond = base_df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
        base_df["phase"] = np.where((base_df["buy_hhmm"] == 925) | is_s_cond, 0, 1)

        srt_b = base_df.sort_values(
            ["buy_date", "phase", "prio", "score", "buy_hhmm", "code"],
            ascending=[True, True, True, False, True, True],
            kind="mergesort",
        )
        by_dt_b = {dt: list(grp.itertuples(index=False)) for dt, grp in srt_b.groupby("buy_date", sort=False)}
        by_dt_e = (
            {
                dt: list(grp.itertuples(index=False))
                for dt, grp in ep45.sort_values(
                    ["buy_date", "prio", "score", "buy_hhmm", "code"],
                    ascending=[True, True, False, True, True],
                    kind="mergesort",
                ).groupby("buy_date", sort=False)
            }
            if not ep45.empty
            else {}
        )
        pool_cache[fm] = {"by_dt_b": by_dt_b, "by_dt_e": by_dt_e}

    ctx: dict[str, Any] = {
        "assets": assets,
        "c_v22": c_v22,
        "cal_5y": cal_5y,
        "cal_idx": cal_idx,
        "last_5y_i": d2i[cal_5y[-1]],
        "dates": dates,
        "tickers": tickers,
        "codes": codes,
        "T": T,
        "N": N,
        "d2i": d2i,
        "t2j": t2j,
        "c2j": c2j,
        "ht": ht,
        "trad": trad,
        "isst": isst,
        "dl": dl,
        "ao": ao,
        "ah": ah,
        "al": al,
        "ac": ac,
        "ac_ff": ac_ff,
        "pac": pac,
        "r1": r1,
        "amty": amty,
        "ma5": ma5,
        "lim_mat": lim_mat,
        "op_ret": op_ret,
        "sellable_close": sellable_close,
        "sellable_open": sellable_open,
        "buyable_open_core": buyable_open_core,
        "dmp_idx": assets["dmp_idx"],
        "name_map": assets["name_map"],
        "nf": assets["nf"],
        "pool_cache": pool_cache,
    }

    for fm in ("030", "050", "080"):
        sr = run_v22_merged_fast(ctx, pd.DataFrame(), merge_mode="EmptyFill_Last", v22_fee_mode=fm)
        if fm == "030":
            tr = sr["trades_df"]
            assert len(tr) == len(champ) == 277, f"V22 baseline len {len(tr)} != 277"
            assert list(zip(tr["buy_date"], tr["code"].astype(str).str.zfill(6), tr["strategy"])) == list(
                zip(champ["buy_date"], champ["code6"], champ["strategy"])
            )
            assert np.max(np.abs(tr["net_ret"].to_numpy(float) - champ["net_ret"].to_numpy(float))) < 1e-12
        base_sims[fm] = sr
        base_evs[fm] = v22.evaluate_d15_full(f"Base_V22_{fm}", "BASE", sr, c_v22, perm_n=0)

    ctx["base_sims"] = base_sims
    ctx["base_evs"] = base_evs
    ctx["v22_day_state"] = _build_v22_day_state(assets, pool_cache["030"]["by_dt_b"], pool_cache["030"]["by_dt_e"])
    _BRIDGE_CTX = ctx
    return ctx


def _fmt_v22_trade(r: Any) -> Optional[dict[str, Any]]:
    if r is None:
        return None
    if isinstance(r, dict):
        return {
            "strategy": str(r.get("strategy", "")),
            "tier": str(r.get("tier", "")),
            "code": str(r.get("code", "")).zfill(6),
            "name": str(r.get("name", "")),
            "buy_date": str(r.get("buy_date", "")),
            "buy_hhmm": int(r.get("buy_hhmm", 0)),
            "exit_date": str(r.get("exit_date", "")),
            "exit_hhmm": int(r.get("exit_hhmm", 0)),
            "ret_pct": round(float(r.get("net_ret", 0.0)) * 100.0, 2),
            "is_untrig": bool(r.get("is_untrig", False)),
        }
    return {
        "strategy": str(r.strategy),
        "tier": str(r.tier),
        "code": str(r.code).zfill(6),
        "name": str(r.name),
        "buy_date": str(r.buy_date),
        "buy_hhmm": int(r.buy_hhmm),
        "exit_date": str(r.exit_date),
        "exit_hhmm": int(r.exit_hhmm),
        "ret_pct": round(float(r.net_ret) * 100.0, 2),
        "is_untrig": bool(r.is_untrig),
    }


def audit_v22_occupancy(ctx: Optional[dict[str, Any]] = None, trigger_set: str | Iterable[str] = "T0_TAPE") -> dict[str, Any]:
    """
    Audit exact V22.0 277-trade slot occupancy at T+1 09:25 and preemption offset for every trigger wave.
    Categories on T+1 09:25:
      - HELD_BY_V22: V22 already holds an active trade (or UNTRIG lock) entering T+1 09:25
      - V22_NEW_ENTRY_T1: V22 slot was open at T+1 start, but V22 Strategy 1..7 opened a new trade on T+1
      - V22_UNTRIG_LOCK_T1: V22 Strategy 1..7 hit an UNTRIG wait lock on T+1
      - EMPTY_AVAILABLE: V22 7 strategies truly empty on T+1 -> Jiushi can buy at T+1 09:25
    """
    if ctx is None:
        ctx = load_bridge_context()
    cal_5y = ctx["cal_5y"]
    cal_idx = ctx["cal_idx"]
    day_state = ctx["v22_day_state"]
    tname, t0_list = resolve_trigger_dates(trigger_set, cal_5y)

    rows: list[dict[str, Any]] = []
    counts = {"HELD_BY_V22": 0, "V22_NEW_ENTRY_T1": 0, "V22_UNTRIG_LOCK_T1": 0, "EMPTY_AVAILABLE": 0}
    preempt_days_list: list[int] = []
    h5_eff_days_list: list[int] = []

    for idx_w, t0 in enumerate(t0_list, start=1):
        i0 = cal_idx[t0]
        bi = i0 + 1
        t1 = cal_5y[bi]
        st = day_state[t1]
        ent_ed = st["entering_ed"]
        ent_eh = st["entering_eh"]
        is_held = bool(ent_ed and ((ent_ed > t1) or (ent_ed == t1 and ent_eh >= 925)))

        preempt_info = None
        preempt_offset = None
        h5_eff_days = None

        if is_held:
            status = "HELD_BY_V22"
            blocker = _fmt_v22_trade(st["entering_hold"])
            status_zh = "已持仓占用"
        elif st["picked"] is not None:
            status = str(st["picked_kind"])
            blocker = _fmt_v22_trade(st["picked"])
            status_zh = "当天新开仓占用(UNTRIG锁)" if status == "V22_UNTRIG_LOCK_T1" else "当天新开仓占用"
        else:
            status = "EMPTY_AVAILABLE"
            blocker = None
            status_zh = "真正空仓可买《反攻》"
            for k in range(1, len(cal_5y) - bi):
                dt_k = cal_5y[bi + k]
                pc = day_state[dt_k]["preempt_cand"]
                if pc is not None:
                    preempt_offset = int(k)
                    preempt_info = {
                        "preempt_date": dt_k,
                        "preempt_label": f"T+{1 + k}",
                        "hold_days_until_preempt": int(k),
                        "preempt_by": _fmt_v22_trade(pc),
                    }
                    preempt_days_list.append(int(k))
                    h5_eff_days = min(5, int(k))
                    h5_eff_days_list.append(h5_eff_days)
                    break

        counts[status] += 1
        rows.append({
            "wave_idx": idx_w,
            "t0_date": t0,
            "buy_date": t1,
            "is_oos": bool(t0 >= "2024-07-01"),
            "status": status,
            "status_zh": status_zh,
            "blocker": blocker,
            "preempt_info": preempt_info,
            "hold_days_until_preempt": preempt_offset,
            "h5_effective_hold_days": h5_eff_days,
        })

    n_tot = len(rows)
    n_emp = counts["EMPTY_AVAILABLE"]
    hist_dist: dict[str, int] = {}
    for d in sorted(preempt_days_list):
        k = f"{d}d"
        hist_dist[k] = hist_dist.get(k, 0) + 1

    return {
        "trigger_set": tname,
        "n_waves": n_tot,
        "counts": counts,
        "occupied_total": n_tot - n_emp,
        "empty_pct": round(n_emp / max(1, n_tot) * 100.0, 1),
        "empty_t0_dates": [r["t0_date"] for r in rows if r["status"] == "EMPTY_AVAILABLE"],
        "preempt_hold_days_list": preempt_days_list,
        "h5_effective_hold_days_list": h5_eff_days_list,
        "hold_days_dist": hist_dist,
        "avg_hold_days_until_preempt": round(float(np.mean(preempt_days_list)), 2) if preempt_days_list else None,
        "med_hold_days_until_preempt": round(float(np.median(preempt_days_list)), 2) if preempt_days_list else None,
        "avg_h5_effective_hold_days": round(float(np.mean(h5_eff_days_list)), 2) if h5_eff_days_list else None,
        "pct_preempted_within_2d": round(float(sum(1 for d in preempt_days_list if d <= 2) / max(1, len(preempt_days_list)) * 100.0), 1),
        "pct_reaching_full_h5_close": round(float(sum(1 for d in preempt_days_list if d > 5) / max(1, len(preempt_days_list)) * 100.0), 1),
        "waves": rows,
    }


def eval_stock_natural_exit(
    ctx: dict[str, Any],
    bi: int,
    j: int,
    exit_mode: str,
    fee_rt: float = 0.0030,
    max_ti: Optional[int] = None,
    max_roll: int = 10,
    fallback_to_last_valid: bool = False,
) -> Optional[dict[str, Any]]:
    """
    Compute exact natural exit for stock index `j` entered at `bi` open (`adj_open[bi, j]`).
    Matches Wave 1 `step1_build_master_pit.py` (`0.00e+00` diff on H1/H2/H3/H5/TRAIL6).
    """
    mode = normalize_exit_mode(exit_mode)
    T_lim = (ctx["T"] - 1) if max_ti is None else min(int(max_ti), ctx["T"] - 1)
    if bi >= T_lim:
        return None

    ao, al, ac = ctx["ao"], ctx["al"], ctx["ac"]
    ht, ma5 = ctx["ht"], ctx["ma5"]
    sell_c = ctx["sellable_close"]

    p_in = float(ao[bi, j])
    if not (p_in > 0 and np.isfinite(p_in)):
        return None

    t_tgt: Optional[int] = None
    if mode == "H1_CLOSE":
        t_tgt = bi + 1
    elif mode == "H2_CLOSE":
        t_tgt = bi + 2
    elif mode == "H3_CLOSE":
        t_tgt = bi + 3
    elif mode == "H5_CLOSE":
        t_tgt = bi + 5
    elif mode in ("TRAIL6", "TRAIL8"):
        thresh = 0.94 if mode == "TRAIL6" else 0.92
        peak = float(ac[bi, j]) if ht[bi, j] else p_in
        for k in range(1, 9):
            tk = bi + k
            if tk > T_lim:
                if not fallback_to_last_valid:
                    return None
                t_tgt = T_lim
                break
            if ht[tk, j]:
                c_tk = float(ac[tk, j])
                peak = max(peak, c_tk)
                if c_tk <= peak * thresh:
                    t_tgt = tk
                    break
        if t_tgt is None:
            t_tgt = bi + 8
    elif mode == "H5_TRAIL6":
        # Hybrid: -6% trailing stop within D1..D5, capped at D5 close
        peak = float(ac[bi, j]) if ht[bi, j] else p_in
        for k in range(1, 6):
            tk = bi + k
            if tk > T_lim:
                if not fallback_to_last_valid:
                    return None
                t_tgt = T_lim
                break
            if ht[tk, j]:
                c_tk = float(ac[tk, j])
                peak = max(peak, c_tk)
                if c_tk <= peak * 0.94:
                    t_tgt = tk
                    break
        if t_tgt is None:
            t_tgt = bi + 5
    elif mode == "H5_TRAIL6_EXT58":
        # Hybrid variant: hold at least H5, then trail -6% from peak across D5..D8
        peak = float(ac[bi, j]) if ht[bi, j] else p_in
        for k in range(1, 9):
            tk = bi + k
            if tk > T_lim:
                if not fallback_to_last_valid:
                    return None
                t_tgt = T_lim
                break
            if ht[tk, j]:
                c_tk = float(ac[tk, j])
                peak = max(peak, c_tk)
                if k >= 5 and c_tk <= peak * 0.94:
                    t_tgt = tk
                    break
        if t_tgt is None:
            t_tgt = bi + 8
    elif mode == "MA5_CLOSE":
        for k in range(1, 9):
            tk = bi + k
            if tk > T_lim:
                if not fallback_to_last_valid:
                    return None
                t_tgt = T_lim
                break
            if ht[tk, j] and np.isfinite(ma5[tk, j]) and ac[tk, j] < ma5[tk, j]:
                t_tgt = tk
                break
        if t_tgt is None:
            t_tgt = bi + 8
    else:
        raise ValueError(mode)

    if t_tgt > T_lim:
        if not fallback_to_last_valid:
            return None
        t_tgt = T_lim

    ei: Optional[int] = None
    roll_cap = (T_lim - t_tgt + 1) if fallback_to_last_valid else max_roll
    for roll in range(roll_cap):
        tk = t_tgt + roll
        if tk > T_lim:
            break
        if sell_c[tk, j]:
            ei = tk
            break

    if ei is None:
        if not fallback_to_last_valid:
            return None
        # Fallback to last valid close before T_lim for suspended/delisted positions inside MTM simulation
        for tk in range(T_lim, bi, -1):
            if ht[tk, j] and np.isfinite(ac[tk, j]) and ac[tk, j] > 0:
                ei = tk
                break
        if ei is None:
            ei = min(bi + 1, T_lim)

    p_out = float(ac[ei, j]) if (np.isfinite(ac[ei, j]) and ac[ei, j] > 0) else float(ctx["ac_ff"][ei, j])
    if not (np.isfinite(p_out) and p_out > 0):
        p_out = p_in
    low_slice = al[bi : ei + 1, j]
    low_min = float(np.nanmin(low_slice)) if np.isfinite(low_slice).any() else p_in
    # Both definitions of drawdown: Step1 (includes fee) and _jiushi_lib (ex-fee %)
    max_float_dd_step1 = float(low_min / p_in - 1.0 - fee_rt)
    worst_dd_pct = round(float(min(0.0, (low_min / p_in - 1.0) * 100.0)), 2)
    net_ret = float((p_out / p_in) * (1.0 - fee_rt) - 1.0)
    return {
        "ei": int(ei),
        "exit_date": str(ctx["dates"][ei]),
        "exit_hhmm": 1500,
        "net_ret": net_ret,
        "max_float_dd_step1": max_float_dd_step1,
        "worst_dd_pct": worst_dd_pct,
        "hold_days": int(ei - bi),
    }


def _safe_stock_mtm(
    ctx: dict[str, Any],
    j: int,
    bi: int,
    ei: int,
    exit_hhmm: int,
    fee_rt: float,
    exit_px_override: Optional[float] = None,
) -> tuple[float, tuple[tuple[int, float], ...], float]:
    """Compute exact daily MTM segments over cal_5y without NaN gaps even on brief suspensions."""
    cal_idx = ctx["cal_idx"]
    ao, al, ac, ac_ff, ht, dates = ctx["ao"], ctx["al"], ctx["ac"], ctx["ac_ff"], ctx["ht"], ctx["dates"]
    b_px = float(ao[bi, j])
    assert b_px > 0 and ei > bi
    prev_px = b_px
    segs: list[tuple[int, float]] = []
    worst_dd = 0.0

    for t in range(bi, ei + 1):
        dt_s = str(dates[t])
        c_idx = cal_idx.get(dt_s)
        low_t = float(al[t, j]) if (ht[t, j] and np.isfinite(al[t, j]) and al[t, j] > 0) else prev_px
        if t == ei and exit_hhmm <= 925:
            e_px = float(ao[t, j]) if exit_px_override is None else float(exit_px_override)
            if not (np.isfinite(e_px) and e_px > 0):
                e_px = prev_px
            worst_dd = min(worst_dd, (e_px / b_px - 1.0) * 100.0)
            mult = (e_px / prev_px) * (1.0 - fee_rt)
            if c_idx is not None:
                segs.append((int(c_idx), float(mult)))
            net_ret = (e_px / b_px) * (1.0 - fee_rt) - 1.0
            return float(net_ret), tuple(segs), round(float(worst_dd), 2)

        if np.isfinite(low_t) and low_t > 0:
            worst_dd = min(worst_dd, (low_t / b_px - 1.0) * 100.0)

        if t < ei:
            c_t = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else (
                float(ac_ff[t, j]) if (np.isfinite(ac_ff[t, j]) and ac_ff[t, j] > 0) else prev_px
            )
            mult = c_t / prev_px
            if c_idx is not None:
                segs.append((int(c_idx), float(mult)))
            prev_px = c_t
        else:
            if exit_px_override is not None:
                e_px = float(exit_px_override)
            else:
                e_px = float(ac[t, j]) if (ht[t, j] and np.isfinite(ac[t, j]) and ac[t, j] > 0) else prev_px
            mult = (e_px / prev_px) * (1.0 - fee_rt)
            if c_idx is not None:
                segs.append((int(c_idx), float(mult)))
            net_ret = (e_px / b_px) * (1.0 - fee_rt) - 1.0
            return float(net_ret), tuple(segs), round(float(worst_dd), 2)
    raise RuntimeError("Unreachable")


def _build_basket_mtm(
    ctx: dict[str, Any],
    legs: list[dict[str, Any]],
    bi: int,
    fee_rt: float,
) -> tuple[float, tuple[tuple[int, float], ...], float, str, int]:
    """
    Build exact equal-weight daily MTM segments across `k` legs (`legs` already carry `ei`, `exit_hhmm`,
    and optional `exit_px_override`). Exited legs sit in cash (1.0x) until `max_ei`.
    """
    k = len(legs)
    assert k >= 1
    cal_idx = ctx["cal_idx"]
    dates = ctx["dates"]
    max_ei = max(int(leg["ei"]) for leg in legs)
    max_eh = max(int(leg["exit_hhmm"]) for leg in legs if int(leg["ei"]) == max_ei)

    # Precompute daily cumulative equity curve V_m[t] for t in [bi..max_ei] starting from V_m = 1/k
    leg_curves: list[dict[int, float]] = []
    leg_intraday_lows: list[dict[int, float]] = []
    for leg in legs:
        j = int(leg["j_idx"])
        ei_m = int(leg["ei"])
        eh_m = int(leg["exit_hhmm"])
        ov_m = leg.get("exit_px_override")
        nr_m, segs_m, _ = _safe_stock_mtm(ctx, j, bi, ei_m, eh_m, fee_rt, exit_px_override=ov_m)
        leg["net_ret"] = float(nr_m)
        leg["exit_date"] = str(dates[ei_m])

        b_px = float(ctx["ao"][bi, j])
        v_cur = 1.0 / k
        curve: dict[int, float] = {}
        lows: dict[int, float] = {}
        # Map segs_m back to date indices in dates
        seg_by_dt = {int(c_i): float(mlt) for c_i, mlt in segs_m}
        for t in range(bi, max_ei + 1):
            if t <= ei_m:
                c_i = cal_idx.get(str(dates[t]))
                mlt = seg_by_dt.get(int(c_i), 1.0) if c_i is not None else 1.0
                v_cur *= mlt
                if t == ei_m and eh_m <= 925:
                    e_px = float(ctx["ao"][t, j]) if ov_m is None else float(ov_m)
                    low_val = (1.0 / k) * (e_px / b_px)
                else:
                    al_t = float(ctx["al"][t, j]) if (ctx["ht"][t, j] and np.isfinite(ctx["al"][t, j]) and ctx["al"][t, j] > 0) else b_px
                    low_val = (1.0 / k) * (al_t / b_px)
                lows[t] = low_val
            else:
                lows[t] = v_cur
            curve[t] = v_cur
        leg_curves.append(curve)
        leg_intraday_lows.append(lows)

    p_prev = 1.0
    segs_port: list[tuple[int, float]] = []
    worst_dd = 0.0
    for t in range(bi, max_ei + 1):
        p_low = sum(lc[t] for lc in leg_intraday_lows)
        worst_dd = min(worst_dd, (p_low - 1.0) * 100.0)
        p_cur = sum(lc[t] for lc in leg_curves)
        c_i = cal_idx.get(str(dates[t]))
        if c_i is not None:
            segs_port.append((int(c_i), float(p_cur / p_prev)))
        p_prev = p_cur

    total_ret = float(p_prev - 1.0)
    return total_ret, tuple(segs_port), round(float(worst_dd), 2), str(dates[max_ei]), int(max_eh)


def eval_index_window(
    ctx: dict[str, Any],
    buy_date: str,
    exit_date: str,
    exit_hhmm: int,
    idx_prefix: str = "csi1000",
    leverage: float = 4.0,
    fee_rt: float = 0.0005,
    annual_interest: float = 0.0,
    exit_px_override: Optional[float] = None,
) -> dict[str, Any]:
    """Extension-safe matching-window index / 4x IM futures evaluator across all dates in dmp_idx."""
    dmp = ctx["dmp_idx"]
    p0 = float(dmp.loc[buy_date, f"{idx_prefix}_open"])
    if exit_px_override is not None:
        pe = float(exit_px_override)
    elif exit_hhmm <= 925:
        pe = float(dmp.loc[exit_date, f"{idx_prefix}_open"])
    else:
        pe = float(dmp.loc[exit_date, f"{idx_prefix}_close"])

    cal_days = max(1, (pd.Timestamp(exit_date) - pd.Timestamp(buy_date)).days)
    int_tot = max(0.0, leverage - 1.0) * annual_interest * (cal_days / 365.0)
    net_ret_L = leverage * ((pe / p0) * (1.0 - fee_rt) - 1.0) - int_tot

    dates = ctx["dates"]
    d2i = ctx["d2i"]
    bi = d2i[buy_date]
    ei = d2i[exit_date]
    worst_dd_1x = 0.0
    worst_dd_L = 0.0
    for ti in range(bi, ei + 1):
        dt_t = str(dates[ti])
        cd_t = max(1, (pd.Timestamp(dt_t) - pd.Timestamp(buy_date)).days)
        int_t = max(0.0, leverage - 1.0) * annual_interest * (cd_t / 365.0)
        if ti == ei and exit_hhmm <= 925:
            low_t = pe
        else:
            low_t = float(dmp.loc[dt_t, f"{idx_prefix}_low"])
        dd1 = (low_t / p0 - 1.0) * 100.0
        ddL = (leverage * ((low_t / p0) * (1.0 - fee_rt) - 1.0) - int_t) * 100.0
        worst_dd_1x = min(worst_dd_1x, dd1)
        worst_dd_L = min(worst_dd_L, ddL)

    min_im_ratio_pct = 100.0
    if leverage > 1.0:
        r_low = worst_dd_1x / 100.0
        notional_low = leverage * (1.0 + r_low)
        eq_low = 1.0 + leverage * r_low - leverage * fee_rt - int_tot
        min_im_ratio_pct = (eq_low / max(1e-6, notional_low)) * 100.0

    return {
        "raw_1x_ret_pct": round((pe / p0 - 1.0) * 100.0, 2),
        "net_ret": float(net_ret_L),
        "worst_dd_1x_pct": round(worst_dd_1x, 2),
        "worst_dd_L_pct": round(worst_dd_L, 2),
        "min_margin_ratio_pct": round(min_im_ratio_pct, 2),
    }


def run_v22_merged_fast(
    ctx: dict[str, Any],
    jiushi_df: pd.DataFrame,
    merge_mode: str = "Preempt_V22",
    v22_fee_mode: str = "030",
    stock_fee_rt: float = 0.0030,
    preempt_friction_bps: float = 0.0,
    preempt_on_untrig_s_only: bool = True,
    bypass_ut_on_entry: bool = False,
) -> dict[str, Any]:
    """
    Fast, exact V22.0 single-slot simulator supporting both:
      - top_k=1 single-stock trades (exact bit-for-bit match to _jiushi_lib.run_v22_merged_jiushi)
      - top_k>=2 equal-weight multi-leg baskets (`legs` field on jiushi records)
    """
    cal_5y = ctx["cal_5y"]
    idx_5y = ctx["cal_idx"]
    nf = ctx["nf"]
    by_dt_b = ctx["pool_cache"][v22_fee_mode]["by_dt_b"]
    by_dt_e = ctx["pool_cache"][v22_fee_mode]["by_dt_e"]

    by_dt_j = (
        {dt: grp.to_dict("records") for dt, grp in jiushi_df.groupby("buy_date", sort=False)}
        if not jiushi_df.empty
        else {}
    )

    taken: list[dict[str, Any]] = []
    waits: list[str] = []
    swaps: list[dict[str, Any]] = []
    cur_hold: Optional[dict[str, Any]] = None
    cur_ed, cur_eh = "", 0

    for dt in cal_5y:
        grp_b = by_dt_b.get(dt, [])
        grp_e = by_dt_e.get(dt, [])
        grp_j = by_dt_j.get(dt, [])

        # Step 1: Preemption check if holding Jiushi past T+1
        if (
            merge_mode == "Preempt_V22"
            and cur_hold is not None
            and cur_hold.get("strategy") == "jiushi"
            and dt > cur_hold["buy_date"]
            and (cur_ed > dt or (cur_ed == dt and cur_eh > 925))
        ):
            legs = cur_hold.get("legs")
            held_codes = (
                {str(lg["code"]).zfill(6) for lg in legs}
                if legs
                else {str(cur_hold["code"]).zfill(6)}
            )

            preempt_cand = None
            if grp_b:
                r0 = grp_b[0]
                if (not bool(r0.is_untrig)) or (not preempt_on_untrig_s_only) or (str(r0.tier) in {"3to4_S(>=102)", "high_S(>=96)"}):
                    if str(r0.code).zfill(6) not in held_codes:
                        preempt_cand = r0
            elif grp_e:
                r0 = grp_e[0]
                if str(r0.code).zfill(6) not in held_codes:
                    preempt_cand = r0

            if preempt_cand is not None:
                cr_bh = int(preempt_cand.buy_hhmm)
                is_0925_known = (cr_bh == 925) or (str(preempt_cand.tier) in {"3to4_S(>=102)", "high_S(>=96)"})
                eh_ex = 925 if is_0925_known else cr_bh
                fr_mult = 1.0 - preempt_friction_bps / 10000.0
                nf_ti = nf["d2i"].get(dt)

                if not legs:
                    j_idx = int(cur_hold.get("j_idx", -1))
                    is_index = j_idx < 0
                    can_sell = True if is_index else (nf_ti is not None and jl._stock_sellable_open(nf, nf_ti, j_idx))
                    if can_sell:
                        orig_exit_dt = cur_hold["exit_date"]
                        orig_ret_pct = round(float(cur_hold["net_ret"]) * 100.0, 2)
                        bi_nf = ctx["d2i"][cur_hold["buy_date"]]
                        px_open = float(ctx["ao"][nf_ti, j_idx])
                        px_close = float(ctx["ac"][nf_ti, j_idx]) if (ctx["ht"][nf_ti, j_idx] and np.isfinite(ctx["ac"][nf_ti, j_idx])) else px_open
                        px_exit = (px_open if is_0925_known else min(px_open, px_close)) * fr_mult
                        nr_new, segs_new, wdd_new = _safe_stock_mtm(
                            ctx, j_idx, bi_nf, nf_ti, eh_ex, stock_fee_rt, exit_px_override=px_exit
                        )
                        cur_hold["net_ret"] = nr_new
                        cur_hold["mtm_use"] = segs_new
                        cur_hold["worst_dd_pct"] = wdd_new
                        cur_hold["exit_date"] = dt
                        cur_hold["exit_hhmm"] = eh_ex
                        cur_hold["preempted_by"] = f"{preempt_cand.strategy}:{preempt_cand.code}"
                        cur_ed = dt
                        cur_eh = 924 if is_0925_known else (cr_bh - 1)
                        swaps.append({
                            "swap_date": dt,
                            "sold_code": cur_hold["code"],
                            "sold_name": cur_hold["name"],
                            "sold_buy_date": cur_hold["buy_date"],
                            "sold_orig_exit": orig_exit_dt,
                            "sold_orig_ret_pct": orig_ret_pct,
                            "sold_preempt_ret_pct": round(float(cur_hold["net_ret"]) * 100.0, 2),
                            "preempt_by_strat": str(preempt_cand.strategy),
                            "preempt_by_code": str(preempt_cand.code).zfill(6),
                            "preempt_by_name": str(preempt_cand.name),
                            "preempt_is_untrig": bool(preempt_cand.is_untrig),
                            "exit_hhmm": eh_ex,
                        })
                        cur_hold = None
                else:
                    # Multi-leg basket preemption: check all still-open legs are sellable at dt open
                    open_legs = [
                        lg for lg in legs
                        if (lg["exit_date"] > dt) or (lg["exit_date"] == dt and int(lg["exit_hhmm"]) > eh_ex)
                    ]
                    can_sell_all = (nf_ti is not None) and all(
                        jl._stock_sellable_open(nf, nf_ti, int(lg["j_idx"])) for lg in open_legs
                    )
                    if can_sell_all:
                        orig_exit_dt = cur_hold["exit_date"]
                        orig_ret_pct = round(float(cur_hold["net_ret"]) * 100.0, 2)
                        bi_nf = ctx["d2i"][cur_hold["buy_date"]]
                        new_legs = []
                        for lg in legs:
                            lg_copy = dict(lg)
                            if (lg_copy["exit_date"] > dt) or (lg_copy["exit_date"] == dt and int(lg_copy["exit_hhmm"]) > eh_ex):
                                jj = int(lg_copy["j_idx"])
                                px_open = float(ctx["ao"][nf_ti, jj])
                                px_close = float(ctx["ac"][nf_ti, jj]) if (ctx["ht"][nf_ti, jj] and np.isfinite(ctx["ac"][nf_ti, jj])) else px_open
                                px_exit = (px_open if is_0925_known else min(px_open, px_close)) * fr_mult
                                lg_copy["ei"] = int(nf_ti)
                                lg_copy["exit_date"] = dt
                                lg_copy["exit_hhmm"] = eh_ex
                                lg_copy["exit_px_override"] = px_exit
                                lg_copy["preempted"] = True
                            new_legs.append(lg_copy)

                        nr_b, segs_b, wdd_b, ed_b, eh_b = _build_basket_mtm(ctx, new_legs, bi_nf, stock_fee_rt)
                        cur_hold["legs"] = new_legs
                        cur_hold["net_ret"] = nr_b
                        cur_hold["mtm_use"] = segs_b
                        cur_hold["worst_dd_pct"] = wdd_b
                        cur_hold["exit_date"] = dt
                        cur_hold["exit_hhmm"] = eh_ex
                        cur_hold["preempted_by"] = f"{preempt_cand.strategy}:{preempt_cand.code}"
                        cur_ed = dt
                        cur_eh = 924 if is_0925_known else (cr_bh - 1)
                        swaps.append({
                            "swap_date": dt,
                            "sold_code": cur_hold["code"],
                            "sold_name": cur_hold["name"],
                            "sold_buy_date": cur_hold["buy_date"],
                            "sold_orig_exit": orig_exit_dt,
                            "sold_orig_ret_pct": orig_ret_pct,
                            "sold_preempt_ret_pct": round(float(cur_hold["net_ret"]) * 100.0, 2),
                            "preempt_by_strat": str(preempt_cand.strategy),
                            "preempt_by_code": str(preempt_cand.code).zfill(6),
                            "preempt_by_name": str(preempt_cand.name),
                            "preempt_is_untrig": bool(preempt_cand.is_untrig),
                            "exit_hhmm": eh_ex,
                        })
                        cur_hold = None

        # Step 2: Normal V22.0 Priority 1..7 Entry
        picked_v22 = False
        deferred_ut = None
        for r in grp_b:
            if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                if bypass_ut_on_entry and bool(r.is_untrig) and grp_j:
                    deferred_ut = r
                    break
                if bool(r.is_untrig):
                    waits.append(r.buy_date)
                    cur_hold = None
                else:
                    rec = r._asdict()
                    taken.append(rec)
                    cur_hold = rec
                cur_ed, cur_eh = str(r.exit_date), int(r.exit_hhmm)
                picked_v22 = True
                break
        if picked_v22:
            continue

        picked_ep = False
        if deferred_ut is None:
            for r in grp_e:
                if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                    rec = r._asdict()
                    taken.append(rec)
                    cur_hold = rec
                    cur_ed, cur_eh = str(r.exit_date), int(r.exit_hhmm)
                    picked_ep = True
                    break
        if picked_ep:
            continue

        # Step 3: Priority 8 Jiushi / Fangong Entry
        entered_j = False
        for jr in grp_j:
            if (not cur_ed) or (jr["buy_date"] > cur_ed) or (jr["buy_date"] == cur_ed and int(jr["buy_hhmm"]) > cur_eh):
                rec = dict(jr)
                taken.append(rec)
                cur_hold = rec
                cur_ed, cur_eh = str(rec["exit_date"]), int(rec["exit_hhmm"])
                entered_j = True
                break

        if (not entered_j) and (deferred_ut is not None):
            waits.append(deferred_ut.buy_date)
            cur_hold = None
            cur_ed, cur_eh = str(deferred_ut.exit_date), int(deferred_ut.exit_hhmm)

    tr_df = pd.DataFrame(taken)
    if not tr_df.empty:
        assert (tr_df["exit_date"] > tr_df["buy_date"]).all(), "T+0 violation"
        for i in range(1, len(tr_df)):
            p, c = tr_df.iloc[i - 1], tr_df.iloc[i]
            if pd.notna(p.get("preempted_by", np.nan)) and p["exit_date"] == c["buy_date"]:
                assert int(c["buy_hhmm"]) >= int(p["exit_hhmm"]), f"Preempt overlap at {i}"
            else:
                assert (c["buy_date"], int(c["buy_hhmm"])) > (p["exit_date"], int(p["exit_hhmm"])), f"Overlap at {i}"

    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    if not tr_df.empty:
        for r in tr_df.itertuples(index=False):
            segs = getattr(r, "mtm_use", None)
            if segs:
                for t_idx, mult in segs:
                    if 0 <= int(t_idx) < T:
                        day_mult[int(t_idx)] *= float(mult)
            else:
                bi, ei = idx_5y.get(r.buy_date), idx_5y.get(r.exit_date)
                if bi is not None and ei is not None and ei > bi:
                    span = ei - bi + 1
                    day_mult[bi : ei + 1] *= (1.0 + float(r.net_ret)) ** (1.0 / span)

    dr_5y = day_mult - 1.0
    nav_5y_tr = float(np.prod(1.0 + tr_df["net_ret"].to_numpy(float))) if not tr_df.empty else 1.0
    mtm_diff_5y = abs(float(np.prod(day_mult)) - nav_5y_tr)
    wf_off = idx_5y[v22.eng.WF_START]
    tr_wf = tr_df[tr_df["buy_date"] >= v22.eng.WF_START] if not tr_df.empty else tr_df
    dr_wf = dr_5y[wf_off:]
    nav_wf_tr = float(np.prod(1.0 + tr_wf["net_ret"].to_numpy(float))) if not tr_wf.empty else 1.0
    mtm_diff_wf = abs(float(np.prod(1.0 + dr_wf)) - nav_wf_tr)
    assert mtm_diff_5y / max(1.0, nav_5y_tr) < 1e-9, f"MTM 5Y diff={mtm_diff_5y}"
    assert mtm_diff_wf / max(1.0, nav_wf_tr) < 1e-9, f"MTM WF diff={mtm_diff_wf}"

    return {
        "trades_df": tr_df,
        "waits": waits,
        "swaps": swaps,
        "dr_5y": dr_5y,
        "dr_wf": dr_wf,
        "mtm_diff_5y": float(mtm_diff_5y),
        "mtm_diff_wf": float(mtm_diff_wf),
    }


def _prepare_scored_picks(
    ctx: dict[str, Any],
    score_df: pd.DataFrame,
    score_col: str,
    t0_list: list[str],
    top_k: int,
    ascending: bool,
    enforce_gap_8pct: bool,
) -> dict[str, list[dict[str, Any]]]:
    """Resolve `score_df` into deterministic Top-K physically buyable candidates per trigger wave."""
    if score_col not in score_df.columns:
        raise KeyError(f"score_col '{score_col}' not in score_df")
    if "t0_date" not in score_df.columns:
        raise KeyError("score_df must contain 't0_date'")

    work = score_df.copy()
    work["t0_date"] = work["t0_date"].astype(str).str[:10]
    work = work[(work["t0_date"] != LIVE_HOLDOUT_DATE) & work["t0_date"].isin(set(t0_list))].copy()
    work[score_col] = pd.to_numeric(work[score_col], errors="coerce")
    work = work[np.isfinite(work[score_col])].copy()
    work[score_col] = np.round(work[score_col].astype(float), 12)

    if "ticker" in work.columns:
        work["br_ticker_norm"] = work["ticker"].astype(str).str.upper()
        work["br_j_idx"] = work["br_ticker_norm"].map(ctx["t2j"])
    elif "code6" in work.columns or "code" in work.columns:
        ccol = "code6" if "code6" in work.columns else "code"
        c6s = work[ccol].astype(str).str.zfill(6)
        work["br_j_idx"] = c6s.map(ctx["c2j"])
        work["br_ticker_norm"] = [
            str(ctx["tickers"][int(j)]) if pd.notna(j) else c6
            for j, c6 in zip(work["br_j_idx"], c6s)
        ]
    else:
        raise KeyError("score_df must contain 'ticker' or 'code'/'code6'")

    work = work[work["br_j_idx"].notna()].copy()
    work["br_j_idx"] = work["br_j_idx"].astype(int)
    work["br_t0_i"] = work["t0_date"].map(ctx["d2i"])
    work = work[work["br_t0_i"].notna()].copy()
    work["br_t0_i"] = work["br_t0_i"].astype(int)
    work["br_t1_i"] = work["br_t0_i"] + 1

    # Physical T+1 buyability check at 09:25
    t1_arr = work["br_t1_i"].to_numpy(int)
    j_arr = work["br_j_idx"].to_numpy(int)
    phys_ok = ctx["buyable_open_core"][t1_arr, j_arr]
    if enforce_gap_8pct:
        op_r = ctx["op_ret"][t1_arr, j_arr]
        phys_ok = phys_ok & (op_r >= -0.08) & (op_r <= 0.08)
    work = work[phys_ok].copy()

    if work.empty:
        return {}

    # Deterministic deduplication per (t0_date, ticker) and deterministic sort
    work = work.sort_values(["t0_date", score_col, "br_ticker_norm"], ascending=[True, ascending, True], kind="mergesort")
    work = work.drop_duplicates(["t0_date", "br_ticker_norm"], keep="first")

    picks_by_t0: dict[str, list[dict[str, Any]]] = {}
    has_sw2 = "sw2" in work.columns
    has_name = "name" in work.columns
    for t0, grp in work.groupby("t0_date", sort=True):
        top_g = grp.head(top_k)
        lst = []
        j_list = top_g["br_j_idx"].to_numpy(int)
        t1_list = top_g["br_t1_i"].to_numpy(int)
        sc_list = top_g[score_col].to_numpy(float)
        sw2_list = top_g["sw2"].astype(str).tolist() if has_sw2 else [""] * len(top_g)
        nm_list = top_g["name"].astype(str).tolist() if has_name else ["?"] * len(top_g)
        for rank_i, (j, bi, sc_v, sw2_v, nm_v) in enumerate(zip(j_list, t1_list, sc_list, sw2_list, nm_list), start=1):
            c6 = str(ctx["codes"][int(j)])
            lst.append({
                "t0_date": str(t0),
                "bi": int(bi),
                "buy_date": str(ctx["dates"][int(bi)]),
                "j_idx": int(j),
                "ticker": str(ctx["tickers"][int(j)]),
                "code6": c6,
                "name": ctx["name_map"].get(c6, nm_v),
                "sw2": sw2_v,
                "score": float(sc_v),
                "pick_rank": rank_i,
            })
        picks_by_t0[str(t0)] = lst
    return picks_by_t0


def _build_fangong_pool_df(
    ctx: dict[str, Any],
    picks_by_t0: dict[str, list[dict[str, Any]]],
    t0_list: list[str],
    exit_mode: str,
    fee_rt: float,
    for_v22: bool,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build either standalone wave picks or V22-compatible trade records (`top_k=1` or `EW_BASKET_TOP{k}`)."""
    max_ti = ctx["last_5y_i"] if for_v22 else (ctx["T"] - 1)
    v22_rows: list[dict[str, Any]] = []
    standalone_records: list[dict[str, Any]] = []

    for t0 in t0_list:
        picks = picks_by_t0.get(t0, [])
        if not picks:
            continue
        bi = int(picks[0]["bi"])
        buy_date = picks[0]["buy_date"]
        legs: list[dict[str, Any]] = []

        for pk in picks:
            j = int(pk["j_idx"])
            ex = eval_stock_natural_exit(
                ctx, bi, j, exit_mode, fee_rt=fee_rt,
                max_ti=max_ti, max_roll=10, fallback_to_last_valid=True,
            )
            if ex is None:
                continue
            legs.append({
                "t0_date": t0,
                "buy_date": buy_date,
                "bi": bi,
                "j_idx": j,
                "ticker": pk["ticker"],
                "code": pk["code6"],
                "name": pk["name"],
                "sw2": pk["sw2"],
                "score": pk["score"],
                "pick_rank": pk["pick_rank"],
                "ei": int(ex["ei"]),
                "exit_date": ex["exit_date"],
                "exit_hhmm": int(ex["exit_hhmm"]),
                "net_ret": float(ex["net_ret"]),
                "worst_dd_pct": float(ex["worst_dd_pct"]),
                "hold_days": int(ex["hold_days"]),
            })

        if not legs:
            continue

        for lg in legs:
            standalone_records.append(dict(lg))

        if for_v22:
            if len(legs) == 1:
                lg = legs[0]
                nr_s, segs_s, wdd_s = _safe_stock_mtm(ctx, lg["j_idx"], bi, lg["ei"], lg["exit_hhmm"], fee_rt)
                v22_rows.append({
                    "t0": t0,
                    "buy_date": buy_date,
                    "buy_hhmm": 925,
                    "exit_date": lg["exit_date"],
                    "exit_hhmm": lg["exit_hhmm"],
                    "j_idx": lg["j_idx"],
                    "code": lg["code"],
                    "name": lg["name"],
                    "sw2": lg["sw2"],
                    "score": lg["score"],
                    "net_ret": nr_s,
                    "mtm_use": segs_s,
                    "worst_dd_pct": wdd_s,
                    "hold_days": lg["hold_days"],
                    "strategy": "jiushi",
                    "tier": "jiushi",
                    "is_untrig": False,
                    "buy_price_val": float(ctx["ao"][bi, lg["j_idx"]]),
                    "is_adj_px": True,
                    "legs": None,
                })
            else:
                nr_b, segs_b, wdd_b, ed_b, eh_b = _build_basket_mtm(ctx, legs, bi, fee_rt)
                v22_rows.append({
                    "t0": t0,
                    "buy_date": buy_date,
                    "buy_hhmm": 925,
                    "exit_date": ed_b,
                    "exit_hhmm": eh_b,
                    "j_idx": -2,
                    "code": "|".join(lg["code"] for lg in legs),
                    "name": "|".join(lg["name"] for lg in legs),
                    "sw2": "|".join(lg["sw2"] for lg in legs),
                    "score": float(np.mean([lg["score"] for lg in legs])),
                    "net_ret": nr_b,
                    "mtm_use": segs_b,
                    "worst_dd_pct": wdd_b,
                    "hold_days": int(max(lg["hold_days"] for lg in legs)),
                    "strategy": "jiushi",
                    "tier": "jiushi",
                    "is_untrig": False,
                    "buy_price_val": np.nan,
                    "is_adj_px": True,
                    "legs": legs,
                })

    return pd.DataFrame(v22_rows), standalone_records


def _summarize_standalone(
    ctx: dict[str, Any],
    standalone_records: list[dict[str, Any]],
    n_expected_waves: int,
    top_k: int,
) -> dict[str, Any]:
    if not standalone_records:
        return {"n_waves": 0, "n_waves_expected": n_expected_waves, "n_trades": 0}

    df = pd.DataFrame(standalone_records)
    wave_rows: list[dict[str, Any]] = []
    for t0, grp in df.groupby("t0_date", sort=True):
        w_ret = float(grp["net_ret"].mean())
        buy_dt = str(grp["buy_date"].iloc[0])
        # Matching-window 4x IM futures per leg averaged (identical if all legs share exit_date)
        im4_list, im4_dd_list, im1_list = [], [], []
        for r in grp.itertuples(index=False):
            e4 = eval_index_window(ctx, r.buy_date, r.exit_date, int(r.exit_hhmm), "csi1000", 4.0, 0.0005, 0.0)
            e1 = eval_index_window(ctx, r.buy_date, r.exit_date, int(r.exit_hhmm), "csi1000", 1.0, 0.0010, 0.0)
            im4_list.append(e4["net_ret"])
            im4_dd_list.append(e4["worst_dd_L_pct"])
            im1_list.append(e1["net_ret"])
        im4_w = float(np.mean(im4_list))
        im1_w = float(np.mean(im1_list))
        wave_rows.append({
            "t0_date": str(t0),
            "buy_date": buy_dt,
            "exit_date": str(grp["exit_date"].max()),
            "is_oos": bool(str(t0) >= "2024-07-01"),
            "k": int(len(grp)),
            "avg_hold_days": round(float(grp["hold_days"].mean()), 2),
            "tickers": "|".join(grp["ticker"].astype(str)),
            "names": "|".join(grp["name"].astype(str)),
            "wave_ret": w_ret,
            "ret_pct": round(w_ret * 100.0, 2),
            "worst_dd_pct": round(float(grp["worst_dd_pct"].min()), 2),
            "im4x_ret": im4_w,
            "im4x_ret_pct": round(im4_w * 100.0, 2),
            "im4x_dd_pct": round(float(min(im4_dd_list)), 2),
            "im1x_ret_pct": round(im1_w * 100.0, 2),
            "excess_vs_im4x_pp": round((w_ret - im4_w) * 100.0, 2),
            "beat_im4x": bool(w_ret > im4_w),
        })

    wdf = pd.DataFrame(wave_rows).sort_values("t0_date").reset_index(drop=True)
    rets = wdf["wave_ret"].to_numpy(float)
    im4s = wdf["im4x_ret"].to_numpy(float)
    dates = wdf["t0_date"].tolist()
    nw = len(rets)

    ex3_idx = np.argsort(rets)[:-3] if nw > 3 else np.arange(nw)
    ex924_m = np.array([d != "2024-09-24" for d in dates], dtype=bool)
    is_m = np.array([d <= "2024-06-30" for d in dates], dtype=bool)
    oos_m = np.array([d >= "2024-07-01" for d in dates], dtype=bool)

    comp_nav = float(np.prod(1.0 + rets))
    im4_nav = float(np.prod(1.0 + im4s))
    sf_im4 = ssa.paired_wave_signflip_test(rets, im4s, n_perm=5000, seed=42)
    wt_zero = ssa.exact_wilcoxon_and_ttest(rets)

    return {
        "slot_mode": "SINGLE_STOCK_TOP1" if top_k == 1 else f"EW_BASKET_TOP{top_k}",
        "n_waves": int(nw),
        "n_waves_expected": int(n_expected_waves),
        "n_trades": int(len(df)),
        "avg_k": round(float(wdf["k"].mean()), 2),
        "avg_hold_days": round(float(wdf["avg_hold_days"].mean()), 2),
        "mean_ret_pct": round(float(np.mean(rets) * 100.0), 2),
        "med_ret_pct": round(float(np.median(rets) * 100.0), 2),
        "std_ret_pct": round(float(np.std(rets, ddof=1) * 100.0), 2) if nw > 1 else 0.0,
        "win_rate_pct": round(float(np.mean(rets > 0) * 100.0), 1),
        "payoff_ratio": round(ssa._payoff_ratio(rets), 2) if np.isfinite(ssa._payoff_ratio(rets)) else 99.0,
        "comp_nav": round(comp_nav, 4),
        "cum_ret_pct": round((comp_nav - 1.0) * 100.0, 2),
        "port_mdd_pct": round(ssa._max_drawdown(rets) * 100.0, 2),
        "worst_wave_pct": round(float(np.min(rets) * 100.0), 2),
        "worst_wave_date": dates[int(np.argmin(rets))],
        "best_wave_pct": round(float(np.max(rets) * 100.0), 2),
        "best_wave_date": dates[int(np.argmax(rets))],
        "ex_top3_mean_pct": round(float(np.mean(rets[ex3_idx]) * 100.0), 2),
        "ex_top3_med_pct": round(float(np.median(rets[ex3_idx]) * 100.0), 2),
        "ex_924_mean_pct": round(float(np.mean(rets[ex924_m]) * 100.0), 2) if ex924_m.any() else None,
        "is_nw": int(is_m.sum()),
        "is_mean_pct": round(float(np.mean(rets[is_m]) * 100.0), 2) if is_m.any() else None,
        "is_med_pct": round(float(np.median(rets[is_m]) * 100.0), 2) if is_m.any() else None,
        "oos_nw": int(oos_m.sum()),
        "oos_mean_pct": round(float(np.mean(rets[oos_m]) * 100.0), 2) if oos_m.any() else None,
        "oos_med_pct": round(float(np.median(rets[oos_m]) * 100.0), 2) if oos_m.any() else None,
        "wilcoxon_p_vs_zero": wt_zero["wilcoxon_p_one_sided"],
        "t_p_vs_zero": wt_zero["t_p_one_sided"],
        "im4x_mean_pct": round(float(np.mean(im4s) * 100.0), 2),
        "im4x_med_pct": round(float(np.median(im4s) * 100.0), 2),
        "im4x_comp_nav": round(im4_nav, 4),
        "im4x_worst_wave_pct": round(float(np.min(im4s) * 100.0), 2),
        "excess_vs_im4x_mean_pp": round(float(np.mean(rets - im4s) * 100.0), 2),
        "beat_im4x_count": int(np.sum(rets > im4s)),
        "beat_im4x_rate_pct": round(float(np.mean(rets > im4s) * 100.0), 1),
        "paired_signflip_vs_im4x_p": sf_im4["p_one_sided_mean"],
        "wave_ledgers": wave_rows,
    }


def _summarize_v22_merge(
    ctx: dict[str, Any],
    sim_res: dict[str, Any],
    base_sim: dict[str, Any],
    base_ev: dict[str, Any],
    occ_audit: dict[str, Any],
    t0_list: list[str],
    picks_by_t0: dict[str, list[dict[str, Any]]],
    tag: str,
    perm_n: int = 1000,
) -> dict[str, Any]:
    c_v22 = ctx["c_v22"]
    cal_idx = ctx["cal_idx"]
    ev = v22.evaluate_d15_full(
        tag, "FANGONG", sim_res, c_v22,
        ref_dr_wf=base_sim["dr_wf"], ref_dr_5y=base_sim["dr_5y"], perm_n=perm_n,
    )
    tr_new = sim_res["trades_df"]
    tr_base = base_sim["trades_df"]
    scis = v22.run_dual_scissors_and_diff(tag, tr_new, tr_base, ev, base_ev)

    rem_v22 = [r for r in scis["diff_rows"] if r["diff_type"] == "REMOVED"]
    mod_v22 = [r for r in scis["diff_rows"] if r["diff_type"] == "MODIFIED"]

    j_tr = tr_new[tr_new["strategy"] == "jiushi"].copy() if not tr_new.empty else pd.DataFrame()
    swaps_by_buy = {s["sold_buy_date"]: s for s in sim_res["swaps"]}
    dmp = ctx["dmp_idx"]

    exec_trades: list[dict[str, Any]] = []
    hold_days_exec: list[int] = []
    exec_t0s: set[str] = set()

    for r in j_tr.itertuples(index=False):
        t0_s = str(getattr(r, "t0", ""))
        exec_t0s.add(t0_s)
        eh = int(r.exit_hhmm)
        hd = int(cal_idx[r.exit_date] - cal_idx[r.buy_date])
        hold_days_exec.append(hd)

        px_over_1000 = None
        if 925 < eh < 1500:
            px_over_1000 = min(float(dmp.loc[r.exit_date, "csi1000_open"]), float(dmp.loc[r.exit_date, "csi1000_close"]))
        e1 = eval_index_window(ctx, r.buy_date, r.exit_date, eh, "csi1000", 1.0, 0.0010, 0.0, px_over_1000)
        e2 = eval_index_window(ctx, r.buy_date, r.exit_date, eh, "csi1000", 2.0, 0.0010, 0.06, px_over_1000)
        e4 = eval_index_window(ctx, r.buy_date, r.exit_date, eh, "csi1000", 4.0, 0.0005, 0.0, px_over_1000)

        sw_info = swaps_by_buy.get(r.buy_date)
        pre_by = getattr(r, "preempted_by", None)
        pre_by_str = str(pre_by) if pd.notna(pre_by) else None
        ret_pct = round(float(r.net_ret) * 100.0, 2)
        im4_pct = round(e4["net_ret"] * 100.0, 2)

        legs_raw = getattr(r, "legs", None)
        legs_fmt = None
        if isinstance(legs_raw, list) and legs_raw:
            legs_fmt = [
                {
                    "ticker": lg["ticker"],
                    "name": lg["name"],
                    "exit_date": lg["exit_date"],
                    "exit_hhmm": int(lg["exit_hhmm"]),
                    "ret_pct": round(float(lg["net_ret"]) * 100.0, 2),
                    "preempted": bool(lg.get("preempted", False)),
                }
                for lg in legs_raw
            ]

        exec_trades.append({
            "t0_date": t0_s,
            "buy_date": str(r.buy_date),
            "exit_date": str(r.exit_date),
            "exit_hhmm": eh,
            "hold_days": hd,
            "code": str(r.code),
            "name": str(r.name),
            "sw2": str(getattr(r, "sw2", "")),
            "ret_pct": ret_pct,
            "worst_dd_pct": getattr(r, "worst_dd_pct", None),
            "preempted": bool(pre_by_str is not None),
            "preempted_by": pre_by_str,
            "orig_exit_date": sw_info["sold_orig_exit"] if sw_info else str(r.exit_date),
            "orig_ret_pct": sw_info["sold_orig_ret_pct"] if sw_info else ret_pct,
            "csi1000_1x_pct": round(e1["net_ret"] * 100.0, 2),
            "csi1000_2x_pct": round(e2["net_ret"] * 100.0, 2),
            "csi1000_4x_pct": im4_pct,
            "csi1000_4x_dd_pct": e4["worst_dd_L_pct"],
            "csi1000_4x_im_mr_pct": e4["min_margin_ratio_pct"],
            "excess_vs_im4x_pp": round(ret_pct - im4_pct, 2),
            "beat_im4x": bool(ret_pct > im4_pct),
            "legs": legs_fmt,
        })

    occ_by_t0 = {w["t0_date"]: w for w in occ_audit["waves"]}
    skipped_waves = []
    for t0 in t0_list:
        if t0 not in exec_t0s:
            w_o = occ_by_t0.get(t0, {})
            has_cands = bool(picks_by_t0.get(t0))
            reason = w_o.get("status", "UNKNOWN") if has_cands else "NO_ELIGIBLE_CANDIDATE"
            skipped_waves.append({
                "t0_date": t0,
                "buy_date": w_o.get("buy_date", ""),
                "reason": reason,
                "blocker": w_o.get("blocker"),
            })

    w = ev["windows"]
    bw = base_ev["windows"]
    j_rets = j_tr["net_ret"].to_numpy(float) * 100.0 if not j_tr.empty else np.array([], dtype=float)
    im4_exec = np.array([t["csi1000_4x_pct"] for t in exec_trades], dtype=float)

    return {
        "n_total_trades": w["FULL_5Y"]["n"],
        "n_fangong_executed": int(len(j_tr)),
        "n_swaps_preempted": int(len(sim_res["swaps"])),
        "n_removed_v22": int(len(rem_v22)),
        "n_modified_v22": int(len(mod_v22)),
        "removed_v22_list": [
            {"buy_date": r["buy_date"], "code": r["code"], "name": r["name"], "strat": r["strategy"], "ret_pct": r["base_ret_pct"]}
            for r in rem_v22
        ],
        "fangong_mean_ret_pct": round(float(j_rets.mean()), 2) if len(j_rets) else None,
        "fangong_med_ret_pct": round(float(np.median(j_rets)), 2) if len(j_rets) else None,
        "fangong_win_rate_pct": round(float((j_rets > 0).mean() * 100.0), 1) if len(j_rets) else None,
        "fangong_avg_hold_days": round(float(np.mean(hold_days_exec)), 2) if hold_days_exec else None,
        "fangong_hold_days_list": hold_days_exec,
        "im4x_matching_mean_pct": round(float(im4_exec.mean()), 2) if len(im4_exec) else None,
        "beat_im4x_exec_count": int(sum(1 for t in exec_trades if t["beat_im4x"])),
        "windows": {
            wn: {
                "nav": w[wn]["nav"],
                "mdd_pct": w[wn]["daily_mdd_pct"],
                "second_mdd_pct": w[wn]["second_mdd_pct"],
                "sharpe": w[wn]["daily_sharpe"],
                "calmar": w[wn]["daily_calmar"],
                "cagr_pct": w[wn]["cagr_pct"],
                "ex_top3_nav": w[wn]["ex_top3_nav"],
                "mult_vs_base": round(w[wn]["nav"] / max(1e-12, bw[wn]["nav"]), 4),
            }
            for wn in w
        },
        "nav_5y": w["FULL_5Y"]["nav"],
        "nav_is": w["IS_2123"]["nav"],
        "nav_oos": w["OOS_2426"]["nav"],
        "nav_wf": w["WF_2326"]["nav"],
        "nav_2526": w["Y2025_2026"]["nav"],
        "nav_2026": w["Y2026"]["nav"],
        "nav_26h2": w["Y2026_H2"]["nav"],
        "mdd_5y_pct": w["FULL_5Y"]["daily_mdd_pct"],
        "sharpe_5y": w["FULL_5Y"]["daily_sharpe"],
        "mdd_oos_pct": w["OOS_2426"]["daily_mdd_pct"],
        "sharpe_oos": w["OOS_2426"]["daily_sharpe"],
        "ex3_5y": w["FULL_5Y"]["ex_top3_nav"],
        "ex3_oos": w["OOS_2426"]["ex_top3_nav"],
        "mult_5y": round(w["FULL_5Y"]["nav"] / bw["FULL_5Y"]["nav"], 4),
        "mult_is": round(w["IS_2123"]["nav"] / bw["IS_2123"]["nav"], 4),
        "mult_oos": round(w["OOS_2426"]["nav"] / bw["OOS_2426"]["nav"], 4),
        "mult_wf": round(w["WF_2326"]["nav"] / bw["WF_2326"]["nav"], 4),
        "mult_2526": round(w["Y2025_2026"]["nav"] / bw["Y2025_2026"]["nav"], 4),
        "mult_2026": round(w["Y2026"]["nav"] / bw["Y2026"]["nav"], 4),
        "beats_all_6_wins": (
            w["FULL_5Y"]["nav"] > bw["FULL_5Y"]["nav"]
            and w["IS_2123"]["nav"] > bw["IS_2123"]["nav"]
            and w["OOS_2426"]["nav"] > bw["OOS_2426"]["nav"]
            and w["WF_2326"]["nav"] > bw["WF_2326"]["nav"]
            and w["Y2025_2026"]["nav"] > bw["Y2025_2026"]["nav"]
            and w["Y2026"]["nav"] > bw["Y2026"]["nav"]
        ),
        "scis_5y_ex_both": scis["cf_5y"]["mult_ex_both"],
        "scis_wf_ex_both": scis["cf_wf"]["mult_ex_both"],
        "paired_t_5y": ev.get("paired_vs_ref_5y", {}).get("paired_t"),
        "paired_p1_5y": ev.get("paired_vs_ref_5y", {}).get("paired_perm_p_1sided"),
        "paired_t_wf": ev.get("paired_vs_ref_wf", {}).get("paired_t"),
        "paired_p1_wf": ev.get("paired_vs_ref_wf", {}).get("paired_perm_p_1sided"),
        "executed_trades": exec_trades,
        "skipped_waves": skipped_waves,
        "swaps": sim_res["swaps"],
    }


def evaluate_scorecard_in_v22(
    score_df: pd.DataFrame,
    score_col: str,
    trigger_set: str | Iterable[str] = "T0_TAPE",
    top_k: int = 1,
    exit_mode: str = "H5_CLOSE",
    preempt: bool = True,
    fee_rt: float = 0.0030,
    ascending: bool = False,
    enforce_gap_8pct: bool = True,
    run_stress: bool = True,
    perm_n: int = 1000,
    ctx: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Standard Wave 2 / Wave 3 evaluation bridge:
      Takes any cross-sectional scorecard (`t0_date`, `ticker`, `score_col`), enforces strict T0/T+1 causality,
      computes standalone 17/22-wave performance + real V22.0 single-slot merged performance (Preempt_V22 or
      EmptyFill_Last) + per-trade 4x IM futures comparison + 50bps/80bps slippage stress tests.

    Explicitly separates `top_k=1` (SINGLE_STOCK_TOP1) vs `top_k=3` (EW_BASKET_TOP3) so basket averages
    are never misrepresented as single-stock full-slot returns.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if ctx is None:
        ctx = load_bridge_context()

    mode_norm = normalize_exit_mode(exit_mode)
    trig_name, t0_list = resolve_trigger_dates(trigger_set, ctx["cal_5y"])
    merge_mode = "Preempt_V22" if preempt else "EmptyFill_Last"
    slot_mode = "SINGLE_STOCK_TOP1" if top_k == 1 else f"EW_BASKET_TOP{top_k}"
    slot_label_zh = "真单仓 (每轮 Top 1 单票)" if top_k == 1 else f"等权分仓 (每轮 Top {top_k} 等权组合，非单票满仓)"

    picks_by_t0 = _prepare_scored_picks(
        ctx, score_df, score_col=score_col, t0_list=t0_list,
        top_k=top_k, ascending=ascending, enforce_gap_8pct=enforce_gap_8pct,
    )
    occ_audit = audit_v22_occupancy(ctx, trigger_set=trigger_set)

    # 1. Standalone evaluation (at fee_rt)
    _, sa_records = _build_fangong_pool_df(ctx, picks_by_t0, t0_list, mode_norm, fee_rt=fee_rt, for_v22=False)
    standalone = _summarize_standalone(ctx, sa_records, n_expected_waves=len(t0_list), top_k=top_k)

    # 2. V22.0 merged evaluation (match fee_rt to nearest V22 fee mode, default "030")
    v22_fm_main = "050" if abs(fee_rt - 0.0050) < 1e-5 else ("080" if abs(fee_rt - 0.0080) < 1e-5 else "030")
    pool_v22_df, _ = _build_fangong_pool_df(ctx, picks_by_t0, t0_list, mode_norm, fee_rt=fee_rt, for_v22=True)
    sim_res = run_v22_merged_fast(
        ctx, pool_v22_df, merge_mode=merge_mode,
        v22_fee_mode=v22_fm_main, stock_fee_rt=fee_rt,
    )
    tag_main = f"{score_col}__{trig_name}__K{top_k}__{mode_norm}__{merge_mode}"
    v22_merged = _summarize_v22_merge(
        ctx, sim_res, ctx["base_sims"][v22_fm_main], ctx["base_evs"][v22_fm_main],
        occ_audit, t0_list, picks_by_t0, tag=tag_main, perm_n=perm_n,
    )

    # 3. 50bps / 80bps Slippage & Preemption Friction Stress Tests
    stress_tests: dict[str, Any] = {}
    if run_stress:
        for fm_lbl, fv in (("050", 0.0050), ("080", 0.0080)):
            _, sa_rec_s = _build_fangong_pool_df(ctx, picks_by_t0, t0_list, mode_norm, fee_rt=fv, for_v22=False)
            sa_s = _summarize_standalone(ctx, sa_rec_s, n_expected_waves=len(t0_list), top_k=top_k)
            pool_s, _ = _build_fangong_pool_df(ctx, picks_by_t0, t0_list, mode_norm, fee_rt=fv, for_v22=True)
            sr_s = run_v22_merged_fast(ctx, pool_s, merge_mode=merge_mode, v22_fee_mode=fm_lbl, stock_fee_rt=fv)
            mg_s = _summarize_v22_merge(
                ctx, sr_s, ctx["base_sims"][fm_lbl], ctx["base_evs"][fm_lbl],
                occ_audit, t0_list, picks_by_t0, tag=f"{tag_main}__FEE{fm_lbl}", perm_n=0,
            )
            stress_tests[f"fee_{int(fv * 10000)}bps"] = {
                "fee_rt": fv,
                "standalone_mean_pct": sa_s.get("mean_ret_pct"),
                "standalone_med_pct": sa_s.get("med_ret_pct"),
                "standalone_comp_nav": sa_s.get("comp_nav"),
                "v22_base_5y_nav": ctx["base_evs"][fm_lbl]["windows"]["FULL_5Y"]["nav"],
                "v22_base_oos_nav": ctx["base_evs"][fm_lbl]["windows"]["OOS_2426"]["nav"],
                "v22_merged_5y_nav": mg_s["nav_5y"],
                "v22_merged_oos_nav": mg_s["nav_oos"],
                "v22_merged_2026_nav": mg_s["nav_2026"],
                "v22_mult_5y": mg_s["mult_5y"],
                "v22_mult_oos": mg_s["mult_oos"],
                "v22_mult_2026": mg_s["mult_2026"],
                "v22_mdd_5y_pct": mg_s["mdd_5y_pct"],
                "n_removed_v22": mg_s["n_removed_v22"],
                "n_fangong_executed": mg_s["n_fangong_executed"],
                "fangong_mean_ret_pct": mg_s["fangong_mean_ret_pct"],
            }
        if preempt:
            sr_f30 = run_v22_merged_fast(
                ctx, pool_v22_df, merge_mode="Preempt_V22", v22_fee_mode=v22_fm_main,
                stock_fee_rt=fee_rt, preempt_friction_bps=30.0,
            )
            mg_f30 = _summarize_v22_merge(
                ctx, sr_f30, ctx["base_sims"][v22_fm_main], ctx["base_evs"][v22_fm_main],
                occ_audit, t0_list, picks_by_t0, tag=f"{tag_main}__FRIC30", perm_n=0,
            )
            stress_tests["preempt_friction_30bps"] = {
                "v22_merged_5y_nav": mg_f30["nav_5y"],
                "v22_merged_oos_nav": mg_f30["nav_oos"],
                "v22_mult_5y": mg_f30["mult_5y"],
                "v22_mult_oos": mg_f30["mult_oos"],
                "n_removed_v22": mg_f30["n_removed_v22"],
                "fangong_mean_ret_pct": mg_f30["fangong_mean_ret_pct"],
            }

    return v22.sanitize_json({
        "config": {
            "score_col": score_col,
            "trigger_set": trig_name,
            "n_trigger_waves": len(t0_list),
            "top_k": int(top_k),
            "slot_mode": slot_mode,
            "slot_label_zh": slot_label_zh,
            "exit_mode": mode_norm,
            "merge_mode": merge_mode,
            "preempt": bool(preempt),
            "fee_rt": float(fee_rt),
            "v22_fee_mode": v22_fm_main,
            "ascending": bool(ascending),
            "enforce_gap_8pct": bool(enforce_gap_8pct),
        },
        "v22_baseline_ref": {
            wn: {
                "nav": ctx["base_evs"][v22_fm_main]["windows"][wn]["nav"],
                "mdd_pct": ctx["base_evs"][v22_fm_main]["windows"][wn]["daily_mdd_pct"],
                "sharpe": ctx["base_evs"][v22_fm_main]["windows"][wn]["daily_sharpe"],
            }
            for wn in ctx["base_evs"][v22_fm_main]["windows"]
        },
        "occupancy_summary": {
            "counts": occ_audit["counts"],
            "empty_t0_dates": occ_audit["empty_t0_dates"],
            "avg_hold_days_until_preempt": occ_audit["avg_hold_days_until_preempt"],
        },
        "standalone": standalone,
        "v22_merged": v22_merged,
        "stress_tests": stress_tests,
    })


__all__ = [
    "CANONICAL_EXIT_MODES",
    "EXPECTED_TAPE17",
    "EXPECTED_UNION22",
    "audit_v22_occupancy",
    "eval_index_window",
    "eval_stock_natural_exit",
    "evaluate_scorecard_in_v22",
    "load_bridge_context",
    "normalize_exit_mode",
    "run_v22_merged_fast",
]
