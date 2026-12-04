#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3c_intraday_confirm_and_exit.py — Test 5m intraday confirmation & 2to3/V25 intraday exits strictly on IS+VAL."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _lib_20cm_metrics as met  # noqa: E402
import _lib_5m_loader as l5  # noqa: E402
import _lib_20cm_data as lib  # noqa: E402


def sim_intraday_variant(
    c6: str,
    bd: str,
    dc: dict[str, Any],
    b5m: dict[tuple[str, str], np.ndarray],
    buy_mode: str = "open0925",
    exit_mode: str = "simple2",
    fee_rt: float = 0.0030,
) -> dict[str, Any] | None:
    """Strictly causal bar[t] -> bar[t+1] open intraday entry & exit simulator."""
    b0 = dc["d2i"][bd]
    n_days = len(dc["dates"])
    arr0 = b5m.get((c6, bd))
    o0 = float(dc["open_raw"][b0])
    pc0 = float(dc["pre_c"][b0])
    zt0 = float(dc["zt_px"][b0])
    dt0 = float(dc["dt_px"][b0])
    adjf0 = float(dc["adjf"][b0])

    buy_px, buy_hhmm = o0, 925
    if buy_mode != "open0925":
        if arr0 is None or len(arr0) < 4:
            return None
        cv = ca = 0.0
        filled = False
        for bi in range(len(arr0) - 1):
            hh, _, bh, _, bc, bv, ba = [float(x) for x in arr0[bi]]
            cv += bv; ca += ba
            vw = (ca / cv) if cv > 0 else bc
            if hh > 1130:
                break
            trig = False
            if buy_mode == "vwap_reclaim_am" and hh >= 940:
                trig = (bc > vw) and (bc > o0) and (bc < zt0 - 0.01)
            elif buy_mode == "open_plus15_am" and hh >= 935:
                trig = (bc >= o0 * 1.015) and (bc < zt0 - 0.01)
            elif buy_mode == "vwap_hold_1000" and hh >= 1000:
                trig = (bc > vw) and (bc >= pc0 * 1.05) and (bc < zt0 - 0.01)
            if trig:
                nxt_o = float(arr0[bi + 1, 1])
                if nxt_o > dt0 + 0.005 and nxt_o < zt0 - 0.005:
                    buy_px = nxt_o
                    buy_hhmm = int(arr0[bi + 1, 0])
                    filled = True
                    break
        if not filled:
            return None

    buy_adj = buy_px * adjf0
    if b0 + 1 >= n_days:
        res = lib._finish_close_or_defer(dc, b0, b0, buy_adj, fee_rt, "eod_data")
        return {**res, "buy_hhmm": buy_hhmm}

    def _run_day_exit_bars(k: int, d1_sealed: bool) -> dict[str, Any] | None:
        arr = b5m.get((c6, dc["dates"][k]))
        if arr is None or len(arr) < 4:
            return None
        ok = float(dc["open_raw"][k])
        pck = float(dc["pre_c"][k])
        ztk = float(dc["zt_px"][k])
        dtk = float(dc["dt_px"][k])
        if exit_mode == "2to3_v232" and d1_sealed and k == b0 + 1 and pck > 0:
            if (ok / pck - 1.0) > 0.184 and ok < ztk - 0.005 and ok > dtk + 0.005:
                nr, pairs = lib._calc_ret_and_mtm(dc, b0, buy_adj, k, ok, fee_rt)
                return {"exit_date": dc["dates"][k], "exit_hhmm": 925, "net_ret": nr, "exit_reason": "hi_open_925", "mtm": pairs}
        cv = ca = 0.0
        pk = ok
        vw_streak = 0
        for bi in range(len(arr) - 1):
            hh, _, bh, _, bc, bv, ba = [float(x) for x in arr[bi]]
            cv += bv; ca += ba
            vw = (ca / cv) if cv > 0 else bc
            pk = max(pk, bh)
            sealed = (bc >= ztk - 0.01)
            vw_streak = (vw_streak + 1) if (bc < vw and not sealed) else 0
            if sealed or bh <= dtk + 0.005:
                continue
            pk_pct = (pk / pck - 1.0) if pck > 0 else 0.0
            cur_pct = (bc / pck - 1.0) if pck > 0 else 0.0
            trig_rsn = None
            if exit_mode == "2to3_v232":
                if (not d1_sealed) and (k == b0 + 1) and hh >= 1030 and vw_streak >= 4:
                    trig_rsn = "u_vwap_1030_k4"
                elif hh >= 1330 and vw_streak >= 3 and cur_pct <= -0.04:
                    trig_rsn = "pm_vwap_1330_m4"
                elif d1_sealed and hh >= 1345 and pk_pct >= 0.16 and cur_pct <= 0.12:
                    trig_rsn = "guard_1345_12"
            elif exit_mode == "v25_trail1315":
                if hh >= 1315 and pk_pct >= 0.08 and (pk_pct - cur_pct) >= 0.035 and bc < vw:
                    trig_rsn = "trail_1315"
            if trig_rsn:
                for bj in range(bi + 1, len(arr)):
                    bo = float(arr[bj, 1])
                    if bo > dtk + 0.005:
                        nr, pairs = lib._calc_ret_and_mtm(dc, b0, buy_adj, k, bo, fee_rt)
                        return {"exit_date": dc["dates"][k], "exit_hhmm": int(arr[bj, 0]), "net_ret": nr, "exit_reason": trig_rsn, "mtm": pairs}
        return None

    # D1 ZT chain or D2
    d1_zt = bool(dc["is_zt"][b0])
    if d1_zt:
        k = b0 + 1
        while k < n_days and (k - b0) <= 10:
            if bool(dc["is_yizi_dt"][k]) and k + 1 < n_days:
                kd = lib._defer_yizi_dt(dc, k)
                nr, pairs = lib._calc_ret_and_mtm(dc, b0, buy_adj, kd, float(dc["open_raw"][kd]), fee_rt)
                return {"buy_hhmm": buy_hhmm, "exit_date": dc["dates"][kd], "exit_hhmm": 925, "net_ret": nr, "exit_reason": "B1_dt_defer", "mtm": pairs}
            if exit_mode != "simple2":
                ex_b = _run_day_exit_bars(k, True)
                if ex_b is not None:
                    return {**ex_b, "buy_hhmm": buy_hhmm}
            if bool(dc["is_zt"][k]):
                k += 1
                continue
            res = lib._finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, "B1_zt_break")
            return {**res, "buy_hhmm": buy_hhmm}
        res = lib._finish_close_or_defer(dc, min(n_days - 1, b0 + 10), b0, buy_adj, fee_rt, "B1_max")
        return {**res, "buy_hhmm": buy_hhmm}

    k1 = b0 + 1
    if bool(dc["is_yizi_dt"][k1]) and k1 + 1 < n_days:
        kd = lib._defer_yizi_dt(dc, k1)
        nr, pairs = lib._calc_ret_and_mtm(dc, b0, buy_adj, kd, float(dc["open_raw"][kd]), fee_rt)
        return {"buy_hhmm": buy_hhmm, "exit_date": dc["dates"][kd], "exit_hhmm": 925, "net_ret": nr, "exit_reason": "D2_dt_defer", "mtm": pairs}
    if exit_mode != "simple2":
        ex_b = _run_day_exit_bars(k1, False)
        if ex_b is not None:
            return {**ex_b, "buy_hhmm": buy_hhmm}
    res = lib._finish_close_or_defer(dc, k1, b0, buy_adj, fee_rt, "d2_close")
    return {**res, "buy_hhmm": buy_hhmm}


def run_pool_mode(
    sub_df: pd.DataFrame,
    raw_base: pd.DataFrame,
    daily_by_code: dict,
    b5m: dict,
    cal: list[str],
    c300: np.ndarray,
    buy_mode: str,
    exit_mode: str,
    prio_col: str,
    label: str,
) -> None:
    rows = []
    for r in sub_df.to_dict("records"):
        c6, bd = r["c6"], r["dt"]
        dc = daily_by_code.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        x30 = sim_intraday_variant(c6, bd, dc, b5m, buy_mode=buy_mode, exit_mode=exit_mode, fee_rt=0.0030)
        if x30 is None:
            continue
        x80 = sim_intraday_variant(c6, bd, dc, b5m, buy_mode=buy_mode, exit_mode=exit_mode, fee_rt=0.0080)
        rows.append({
            **r,
            "buy_hhmm": int(x30["buy_hhmm"]),
            "int_ret_030": float(x30["net_ret"]),
            "int_ret_080": float(x80["net_ret"]),
            "int_exit_date": str(x30["exit_date"]),
            "int_exit_hhmm": int(x30["exit_hhmm"]),
            "int_mtm_030": json.dumps(x30["mtm"]),
            "int_mtm_080": json.dumps(x80["mtm"]),
        })
    if not rows:
        print(f"  {label:40s} | n=0", flush=True)
        return
    df_p = pd.DataFrame(rows)
    sl = met.select_single_slot(df_p, prio_col, exit_col="int_exit_date", hhmm_col="int_exit_hhmm", buy_hhmm_col="buy_hhmm")
    r30 = met.eval_dual_epochs(df_p, sl, raw_base, cal, c300, ret_col="int_ret_030", mtm_col="int_mtm_030", o2t1_col="o2t1c_ret_030")
    r80 = met.eval_dual_epochs(df_p, sl, raw_base, cal, c300, ret_col="int_ret_080", mtm_col="int_mtm_080", o2t1_col="o2t1c_ret_030")
    s_is = r30["slot"].get("IS_21_23", {})
    s_va = r30["slot"].get("VAL_2024", {})
    s_24 = r30["slot"].get("IS_21_24", {})
    s_80 = r80["slot"].get("IS_21_24", {})
    print(
        f"  {label:40s} | pool={len(df_p):3d} sl={len(sl):3d} | "
        f"IS:{s_is.get('mean_pct') or 0:+5.2f}%(ex3={s_is.get('ex3_mean_pct') or 0:+5.2f}) | "
        f"VAL:{s_va.get('mean_pct') or 0:+5.2f}%(n={s_va.get('n',0):2d},ex3={s_va.get('ex3_mean_pct') or 0:+5.2f}) | "
        f"21-24:sl={s_24.get('mean_pct') or 0:+5.2f}%(nav={s_24.get('nav',1):6.2f}x,mdd={s_24.get('mdd_pct',0):4.1f}%) 80b={s_80.get('mean_pct') or 0:+5.2f}%",
        flush=True,
    )


def main() -> None:
    u_tr = pickle.load(open(CACHE_DIR / "universe_trunc2024.pkl", "rb"))
    elig = u_tr["elig"]
    cal = u_tr["cal_dates"]
    d2i = {d: i for i, d in enumerate(cal)}
    c300 = u_tr["csi300_ret"]
    daily_by_code = u_tr["daily_by_code"]
    clean = elig[elig["non_yizi_prev"]].copy().reset_index(drop=True)
    op = clean["open_ret"]
    lt16 = clean["prev_mkt20_zt"] < 16
    sl10 = clean["prev_seal_ratio"].fillna(0) < 0.10
    rturn25 = (clean["prev_turn_pct"] / (1.0 - clean["prev_lock_top10_pct"].fillna(0) / 100.0).clip(lower=0.05)) >= 25.0
    noYZ = clean["mkt20_yz0925"] == 0
    zt60 = clean["prev_zt_cnt_60d"].fillna(0) >= 2
    sc_a = noYZ.astype(int) + sl10.astype(int) + zt60.astype(int) + (clean["prev_low_ret"].fillna(0) <= 0).astype(int) + (clean["prev_mkt10_zt"].fillna(0) > 55).astype(int)
    clean["_sc_a"] = sc_a
    clean["_prio"] = clean["prev_amt_yi"].fillna(0.0)

    is_12 = clean["prev_streak"] == 1
    is_23 = clean["prev_streak"] == 2
    raw_12 = clean[is_12].copy()
    raw_23 = clean[is_23].copy()

    pools = [
        ("ArchA_4rule", clean[is_12 & op.between(-0.07, -0.03, inclusive="left") & lt16 & noYZ & sl10 & zt60].copy(), raw_12, "_prio"),
        ("ArchA_sc3", clean[is_12 & op.between(-0.07, -0.03, inclusive="left") & lt16 & (sc_a >= 3)].copy(), raw_12, "_sc_a"),
        ("ArchB_rt25", clean[is_12 & op.between(0.07, 0.12, inclusive="left") & lt16 & rturn25].copy(), raw_12, "_prio"),
        ("ArchB_sl10", clean[is_12 & op.between(0.07, 0.12, inclusive="left") & lt16 & sl10].copy(), raw_12, "_prio"),
        ("ArchC_2to3", clean[is_23 & op.between(0.03, 0.08, inclusive="left")].copy(), raw_23, "_prio"),
    ]

    need = set()
    for _, sdf, _, _ in pools:
        for c6, bd, ed in zip(sdf["c6"], sdf["dt"], sdf["simp_exit_date"]):
            i0 = d2i.get(bd); i1 = d2i.get(ed)
            if i0 is not None:
                for k in range(i0, min(len(cal), (i1 if i1 is not None else i0 + 1) + 1)):
                    need.add((c6, cal[k]))
    raw_open_map = {(c6, dc["dates"][i]): float(dc["open_raw"][i]) for c6, dc in daily_by_code.items() for i in range(len(dc["dates"]))}
    b5m = l5.load_5m_for_pairs(need, raw_open_map, max_dt="2024-12-31", allow_baostock=False)
    print(f"[Step 3c] Loaded {len(b5m)}/{len(need)} ({len(b5m)/max(1,len(need))*100:.1f}%) local/cached 5m pairs <=2024-12-31", flush=True)

    for pname, sdf, rb, pc in pools:
        print(f"\n=== Intraday Entry & Exit Check: {pname} (pool={len(sdf)}) ===", flush=True)
        for bm, em in [
            ("open0925", "simple2"),
            ("open0925", "2to3_v232"),
            ("open0925", "v25_trail1315"),
            ("vwap_reclaim_am", "simple2"),
            ("vwap_reclaim_am", "2to3_v232"),
            ("open_plus15_am", "simple2"),
        ]:
            run_pool_mode(sdf, rb, daily_by_code, b5m, cal, c300, bm, em, pc, f"{pname}|{bm}|{em}")


if __name__ == "__main__":
    main()
