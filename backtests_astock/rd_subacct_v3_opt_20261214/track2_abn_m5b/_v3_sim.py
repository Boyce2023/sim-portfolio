#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_v3_sim.py — Unified strict-PIT daily + 5m exit tree simulator."""
from __future__ import annotations

import json, os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _v3_common as vc  # noqa: E402
import _common_26h2 as c26  # noqa: E402


def sim_exit_daily(
    stk: dict[str, Any], b0: int, c6: str,
    idx_m: dict[str, float], t10: list[str], t30: list[str],
    cfg: dict[str, Any], fee_rt: float = 0.0080,
) -> dict[str, Any]:
    """Simulate strict-PIT daily exit tree with 93% abn TP, D0/Dk weak cut, ZT lock, and trail lock."""
    dts, opens, highs, closes = stk["dates"], stk["open"], stk["high"], stk["close"]
    pcs, adj_c, qfs = stk["pre_close"], stk["adj_close"], stk["qfq_factor"]
    is_zt, is_yz = stk["is_zt"], stk["is_yz"]
    mkt = stk["mkt"]
    n = len(dts)
    if b0 + 1 >= n:
        return {"ok": False}
    qf0 = float(qfs[b0]) if float(qfs[b0]) > 0 else 1.0
    buy_px = float(opens[b0])
    buy_adj = buy_px / qf0
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"ok": False}

    hold_cap = int(cfg.get("hold_cap", 1))
    max_zt_hold = int(cfg.get("max_zt_hold", 8))
    use_zt_ride = bool(cfg.get("zt_ride", True))
    use_93 = bool(cfg.get("abn93", True))
    d0_cut = cfg.get("d0_cut", None)          # e.g. -0.03: D0 close <= cut -> D1 09:25 sell
    dk_open_sl = cfg.get("dk_open_sl", None)  # e.g. -0.05: Dk open <= sl -> Dk 09:25 sell
    dk_close_cut = cfg.get("dk_close_cut", None)  # e.g. -0.04: Dk close <= cut -> Dk+1 09:25 sell
    trail_trig = cfg.get("trail_trig", None)  # e.g. 0.08: peak >= trig & close <= peak - trail_dd -> Dk close
    trail_dd = float(cfg.get("trail_dd", 0.05))
    d0_zt_only = bool(cfg.get("d0_zt_only", False))  # if True, only ride ZT if D0 hit ZT (like S4_Pure ZT93)

    mult_dn = 0.80 if mkt == "20cm" else 0.90
    d0_ret = float(adj_c[b0]) / buy_adj - 1.0
    if d0_cut is not None and (not bool(is_zt[b0])) and d0_ret <= float(d0_cut):
        ex_k, ex_px, ex_hh, rsn = vc.defer_open(stk, b0 + 1)
        rsn = f"D0Weak_{rsn}"
    elif d0_zt_only and (not bool(is_zt[b0])):
        ex_k, ex_px, ex_hh, rsn = vc.defer_close(stk, b0 + hold_cap)
        rsn = f"T{hold_cap}_{rsn}"
    else:
        pk = max(0.0, (float(highs[b0]) / qf0) / buy_adj - 1.0)
        ex_k = ex_px = ex_hh = rsn = None
        k = b0 + 1
        in_zt_chain = bool(is_zt[b0])
        while k < n:
            qfk = float(qfs[k]) if float(qfs[k]) > 0 else 1.0
            op_k, hi_k = float(opens[k]), float(highs[k])
            op_ret = (op_k / qfk) / buy_adj - 1.0
            pk = max(pk, (hi_k / qfk) / buy_adj - 1.0)
            cl_ret = float(adj_c[k]) / buy_adj - 1.0
            dt_px = vc.round_px_half_up(float(pcs[k]), mult_dn)
            locked_dt = vc.is_dt_locked_open(opens, highs, pcs, mkt, k)

            if use_93 and (in_zt_chain or bool(is_zt[k - 1])):
                pl = c26._double_dev_px_93_causal(c6, dts, adj_c, qfs, k, idx_m, t10, t30)
                if op_k >= pl and op_k > dt_px + 0.005:
                    ex_k, ex_px, ex_hh, rsn = k, op_k, 925, "DEV93_Open"
                    break
                if hi_k >= pl and hi_k > dt_px + 0.005:
                    ex_k, ex_px, ex_hh, rsn = k, max(op_k, pl), 1400, "DEV93_Intra"
                    break

            if dk_open_sl is not None and (not locked_dt) and op_ret <= float(dk_open_sl):
                ex_k, ex_px, ex_hh, rsn = k, op_k, 925, "DkOpenSL"
                break

            if use_zt_ride and bool(is_zt[k]) and (k - b0) < max_zt_hold and k < n - 1:
                in_zt_chain = True
                k += 1
                continue

            if in_zt_chain and (not bool(is_zt[k])):
                ex_k, ex_px, ex_hh, rsn = vc.defer_close(stk, k)
                rsn = f"ZTBreak_{rsn}"
                break

            if (k - b0) >= hold_cap or k >= n - 1:
                ex_k, ex_px, ex_hh, rsn = vc.defer_close(stk, k)
                rsn = f"T{hold_cap}_{rsn}"
                break

            if trail_trig is not None and pk >= float(trail_trig) and cl_ret <= pk - trail_dd:
                ex_k, ex_px, ex_hh, rsn = vc.defer_close(stk, k)
                rsn = f"Trail_{rsn}"
                break

            if dk_close_cut is not None and cl_ret <= float(dk_close_cut):
                ex_k, ex_px, ex_hh, rsn = vc.defer_open(stk, k + 1)
                rsn = f"DkWeak_{rsn}"
                break
            k += 1

        if ex_k is None:
            ex_k, ex_px, ex_hh, rsn = vc.defer_close(stk, n - 1)

    qfe = float(qfs[ex_k]) if float(qfs[ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    nr = (1.0 + gr) * (1.0 - fee_rt) - 1.0
    segs = c26.build_daily_mtm_segs(dts, adj_c, b0, ex_k, buy_adj, ex_adj, fee_rt)
    return {
        "ok": True, "buy_date": dts[b0], "buy_hhmm": 925, "buy_px": float(buy_px),
        "exit_date": str(dts[ex_k])[:10], "exit_hhmm": int(ex_hh), "sell_px": float(ex_px),
        "exit_reason": rsn, "hold_days": int(ex_k - b0),
        "gross_ret": float(gr), "net_ret_080": float(nr),
        "mtm_pairs_json": json.dumps(segs),
    }


def sim_exit_5m(
    stk: dict[str, Any], bars_5m: dict[tuple[str, str], np.ndarray],
    b0: int, c6: str, idx_m: dict[str, float], t10: list[str], t30: list[str],
    cfg: dict[str, Any], fee_rt: float = 0.0080,
) -> tuple[bool, dict[str, Any]]:
    """Strict same-sample 5m exit: returns (has_5m_on_decision_day, sim_result)."""
    dts, opens, highs, closes = stk["dates"], stk["open"], stk["high"], stk["close"]
    pcs, adj_c, qfs = stk["pre_close"], stk["adj_close"], stk["qfq_factor"]
    is_zt = stk["is_zt"]
    mkt = stk["mkt"]
    n = len(dts)
    if b0 + 1 >= n:
        return False, {"ok": False}
    qf0 = float(qfs[b0]) if float(qfs[b0]) > 0 else 1.0
    buy_px = float(opens[b0])
    buy_adj = buy_px / qf0
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return False, {"ok": False}

    # Find decision day k (skip D0/D1 pure ZT lock days)
    k = b0 + 1
    if bool(is_zt[b0]):
        while k < n - 1 and (k - b0) < 8 and bool(is_zt[k]):
            k += 1
    bmat = bars_5m.get((c6, str(dts[k])[:10]))
    if bmat is None or bmat.shape[0] < 40 or vc.is_dt_locked_open(opens, highs, pcs, mkt, k):
        return False, sim_exit_daily(stk, b0, c6, idx_m, t10, t30, cfg, fee_rt)

    # bmat cols: hhmm_int, open, high, low, close, volume, amount
    vol = np.maximum(bmat[:, 5], 0.0)
    c_vol = np.cumsum(vol)
    c_pv = np.cumsum(bmat[:, 4] * vol)
    vwap = np.where(c_vol > 0, c_pv / np.maximum(c_vol, 1e-9), bmat[:, 4])
    zt_k = vc.round_px_half_up(float(pcs[k]), 1.20 if mkt == "20cm" else 1.10)
    dt_k = vc.round_px_half_up(float(pcs[k]), 0.80 if mkt == "20cm" else 0.90)
    mode_5m = str(cfg.get("mode_5m", "1030_vwap"))
    pk = float(bmat[0, 2])
    ex_k = ex_px = ex_hh = rsn = None
    for j in range(1, len(bmat) - 1):
        pk = max(pk, float(bmat[j, 2]))
        hh = int(bmat[j, 0])
        px_c = float(bmat[j, 4])
        if px_c >= zt_k - 0.011:
            continue
        trig = False
        if mode_5m == "1030_vwap":
            if hh >= 1030 and px_c < vwap[j] and px_c < buy_px:
                trig, rsn = True, "5m_1030_BreakVWAP_Weak"
        elif mode_5m == "1345_fade":
            spk = (pk / buy_px - 1.0) >= 0.05 and (pk - px_c) / pk >= 0.03
            if (hh >= 1030 and px_c < vwap[j] and px_c < buy_px) or (hh >= 1345 and spk):
                trig, rsn = True, "5m_1345_FadeLock"
        if trig:
            nx_op = float(bmat[j + 1, 1])
            nx_hh = int(bmat[j + 1, 0])
            if nx_op > dt_k + 0.011:
                ex_k, ex_px, ex_hh = k, nx_op, nx_hh
                break
    if ex_k is None:
        return True, sim_exit_daily(stk, b0, c6, idx_m, t10, t30, cfg, fee_rt)

    qfe = float(qfs[ex_k]) if float(qfs[ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    nr = (1.0 + gr) * (1.0 - fee_rt) - 1.0
    segs = c26.build_daily_mtm_segs(dts, adj_c, b0, ex_k, buy_adj, ex_adj, fee_rt)
    return True, {
        "ok": True, "buy_date": dts[b0], "buy_hhmm": 925, "buy_px": float(buy_px),
        "exit_date": str(dts[ex_k])[:10], "exit_hhmm": int(ex_hh), "sell_px": float(ex_px),
        "exit_reason": rsn, "hold_days": int(ex_k - b0),
        "gross_ret": float(gr), "net_ret_080": float(nr),
        "mtm_pairs_json": json.dumps(segs),
    }
